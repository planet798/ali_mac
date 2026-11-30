"""Audit full MAC shards in Arrow batches and render measured Phase 1 findings."""

import ast
from collections import Counter
from heapq import nsmallest
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import psutil
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.data.schema import AD_COLS, LABEL_COLS, MM_COLS, PAD_TOKEN, SEQ_COLS, SEQ_LEN, USER_COLS, USER_ID_COL

BATCH_SIZE = 65536
MIB = 1024**2
VAL = "data/train/train-19.parquet"
TEST = "data/test/test.parquet"
CAT_SOURCE = "reference/PyMAL/utils/utils.py"
CAT_ORDER = ["last", "first", "linear", "mta"]
STATIC_COLS = ["ad_feat0", "context_feat0", "ad_feat2", "ad_feat1"]
TOP_K = (1, 100, 10000, 65536)
MML_PAPER = {"last": 0.05, "first": -0.03}
PAPER = "https://arxiv.org/html/2603.02184v2"
LABEL_QUANTILES = (0, 10, 25, 50, 75, 90, 99, 100)
USER_QUANTILES = (0, 50, 75, 90, 95, 99, 100)
MM_QUANTILES = (0, 1, 5, 50, 95, 99, 100)
PAD_JSON = json.dumps(PAD_TOKEN).encode()


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def percentiles(values, points, *, overwrite=False):
    keys = [{0: "min", 100: "max"}.get(p, f"p{p:02d}") for p in points]
    if not values.size:
        return dict.fromkeys(keys)
    return dict(zip(keys, np.percentile(values, points, overwrite_input=overwrite).tolist()))


def peak_rss_mib():
    mem = psutil.Process().memory_info()
    peak = getattr(mem, "peak_wset", mem.rss)
    if sys.platform == "linux":
        from resource import RUSAGE_SELF, getrusage

        peak = max(peak, getrusage(RUSAGE_SELF).ru_maxrss * 1024)
    return peak / MIB


def progress(message):
    peak = peak_rss_mib()
    print(f"{message} | Peak RSS {peak:.2f} MiB", flush=True)
    if peak >= 4096:
        raise RuntimeError(f"Peak RSS exceeded the 4096 MiB guardrail ({peak:.2f} MiB)")


def vocab_entries(path):
    if path.stat().st_size <= 10 * 1000**2:
        with path.open(encoding="utf-8") as file:
            yield from json.load(file).items()
        return

    # The released large vocabs have one flat JSON object member per line.
    with path.open("rb") as file:
        if file.readline().strip() != b"{":
            raise ValueError(f"Expected a top-level JSON object in {path}")
        for line in file:
            line = line.strip()
            if line == b"}":
                return
            token, separator, encoded_id = line.rpartition(b":")
            token = token.rstrip()
            if not separator or token[:1] != b'"' or token[-1:] != b'"':
                raise ValueError(f"Expected one vocabulary entry per line in {path}")
            category_id = int(encoded_id.rstrip(b","))
            decoded = json.loads(token) if category_id < 2 or token == PAD_JSON or b"\\" in token else None
            yield decoded, category_id
    raise ValueError(f"Missing closing brace in {path}")


def audit_vocabs():
    directory = ROOT / "data/vocabs"
    paths = sorted(directory.glob("*.json"))
    expected = {USER_ID_COL, *USER_COLS, *AD_COLS}
    if {path.stem for path in paths} != expected:
        raise ValueError(f"Expected exactly the MAC vocabularies in {directory}")
    stats = {}
    for path in paths:
        entries, max_id = 0, -1
        id_0, id_1, pad_id = None, None, "MISSING"
        for token, category_id in vocab_entries(path):
            entries += 1
            if category_id > max_id:
                max_id = category_id
            if category_id == 0:
                id_0 = token
            elif category_id == 1:
                id_1 = token
            if token == PAD_TOKEN:
                pad_id = category_id
        stats[path.stem] = {"entries": entries, "max_id": max_id, "id_0": id_0, "id_1": id_1, "pad_id": pad_id}
    return stats


def verify_cat_order():
    tree = ast.parse((ROOT / CAT_SOURCE).read_text(encoding="utf-8"))
    log_loss = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "log_loss")
    order = next(
        node.args[0] for node in ast.walk(log_loss)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "enumerate"
    )
    if ast.literal_eval(order) != CAT_ORDER:
        raise ValueError(f"Unexpected CAT bit order in {CAT_SOURCE}:{order.lineno}")
    return {"bit_order": CAT_ORDER, "source": CAT_SOURCE, "line": order.lineno}


def batches(parquet, columns):
    rows = 0
    for batch in parquet.iter_batches(batch_size=BATCH_SIZE, columns=columns, use_threads=False):
        rows += batch.num_rows
        yield {name: batch.column(index) for index, name in enumerate(batch.schema.names)}
    if rows != parquet.metadata.num_rows:
        raise ValueError(f"Read {rows} rows, expected {parquet.metadata.num_rows}")


def arrow_counts(values):
    counts = pc.value_counts(values)
    return dict(zip(counts.field("values").to_pylist(), counts.field("counts").to_pylist()))


def numeric_integrity(array, values):
    return {
        "none": array.null_count,
        "nan": int(np.count_nonzero(np.isnan(values))) - array.null_count,
        "inf": int(np.count_nonzero(np.isinf(values))),
    }


class Users:
    def __init__(self, rows):
        self.index = {}
        self.clicks = np.zeros(rows, dtype=np.int32)
        self.positives = np.zeros((len(LABEL_COLS), rows), dtype=np.int32)
        self.negatives = np.zeros_like(self.positives)

    def add(self, values, positive, negative):
        encoded = pc.dictionary_encode(values, null_encoding="encode")
        tokens = encoded.dictionary.to_pylist()
        group = np.fromiter((self.index.setdefault(token, len(self.index)) for token in tokens),
                            dtype=np.intp, count=len(tokens))
        codes = encoded.indices.to_numpy()
        self.clicks[group] += np.bincount(codes, minlength=group.size)
        for i, (pos, neg) in enumerate(zip(positive, negative)):
            self.positives[i, group] += np.bincount(codes[pos], minlength=group.size)
            self.negatives[i, group] += np.bincount(codes[neg], minlength=group.size)

    def summarize(self, rows, *, paths):
        size = len(self.index)
        clicks = self.clicks[:size]
        positives, negatives = self.positives[:, :size], self.negatives[:, :size]
        assert clicks.sum() == rows
        coverage = {}
        for col, pos, neg in zip(LABEL_COLS, positives, negatives):
            valid = (pos > 0) & (neg > 0)
            users, covered = int(valid.sum()), int(clicks[valid].sum())
            coverage[col] = {
                "valid_users": users, "user_share": ratio(users, size),
                "valid_clicks": covered, "click_share": ratio(covered, rows),
            }
        summary = {
            "unique": size, "pad_token_clicks": int(clicks[self.index[PAD_TOKEN]]) if PAD_TOKEN in self.index else 0,
            "null_user_clicks": int(clicks[self.index[None]]) if None in self.index else 0,
            "clicks_per_user": percentiles(clicks, USER_QUANTILES) | {"mean": float(clicks.mean())},
            "gauc_coverage": coverage,
        }
        if paths:
            last = positives[LABEL_COLS.index("last")]
            linear = positives[LABEL_COLS.index("linear")]
            has_last = last > 0
            masks = {
                "[1.0, 1.0]": linear == last,
                "(1.0, 2.0]": (linear > last) & (linear <= 2 * last),
                "(2.0, 4.0]": (linear > 2 * last) & (linear <= 4 * last),
                "(4.0, +inf)": linear > 4 * last,
                "< 1.0": linear < last,
            }
            summary["path_complexity"] = {
                bucket: {"users": int(mask[has_last].sum()), "clicks": int(clicks[has_last & mask].sum())}
                for bucket, mask in masks.items()
            }
            assert sum(row["users"] for row in summary["path_complexity"].values()) == has_last.sum()
        return summary


class SequenceIntegrity:
    def __init__(self):
        self.lengths = Counter()
        self.integrity = Counter(none=0)

    def add(self, lengths, values, *, numeric):
        sizes, counts = np.unique(lengths, return_counts=True)
        self.lengths.update({int(size): int(count) for size, count in zip(sizes, counts)})
        if numeric:
            numbers = values.to_numpy(zero_copy_only=False)
            self.integrity.update(numeric_integrity(values, numbers))
            self.integrity["outside_unit_range"] += int(np.count_nonzero((numbers < -1) | (numbers > 1)))
        else:
            self.integrity["none"] += values.null_count

    def summarize(self, rows):
        assert sum(self.lengths.values()) == rows
        return {
            "length_counts": {str(size) if size >= 0 else "null": count for size, count in sorted(self.lengths.items())},
            "slots": sum(size * count for size, count in self.lengths.items() if size >= 0),
            **self.integrity,
        }


def unpack_lists(array):
    lengths = pc.fill_null(pc.list_value_length(array), -1).to_numpy()
    return lengths, pc.list_flatten(array)


def scan_clicks(parquet, *, validation_counts=None, validation_users=None):
    validation = validation_counts is None
    rows = parquet.metadata.num_rows
    users = Users(rows)
    fields = [USER_ID_COL, *STATIC_COLS, *LABEL_COLS]
    label_stats = {col: Counter() for col in LABEL_COLS}
    if validation:
        counts = {col: Counter() for col in STATIC_COLS}
        positive_weights = {col: [] for col in LABEL_COLS}
        cat = np.zeros(16, dtype=np.int64)
        mml_sum = dict.fromkeys(MML_PAPER, 0.0)
        mml_count = Counter()
    else:
        oov = Counter()
        test_items = set()

    for index, batch in enumerate(batches(parquet, fields), 1):
        weights, positive, negative = {}, {}, {}
        for col, stats in label_stats.items():
            array = batch[col]
            values = array.to_numpy(zero_copy_only=False)
            weights[col] = values
            positive[col] = values > 0
            negative[col] = values <= 0
            stats.update(numeric_integrity(array, values))
            stats["negative"] += int(np.count_nonzero(values < 0))
            stats["positive"] += int(positive[col].sum())
            if validation:
                observed = values[positive[col]]
                positive_weights[col].append(observed)
                stats["between_0_and_1"] += int(np.count_nonzero(observed < 1))
                stats["equal_1"] += int(np.count_nonzero(observed == 1))
                stats["above_1"] += int(np.count_nonzero(observed > 1))

        users.add(batch[USER_ID_COL], positive.values(), negative.values())
        for col in STATIC_COLS:
            observed = arrow_counts(batch[col])
            if validation:
                counts[col].update(observed)
            else:
                oov[col] += sum(int(count) for token, count in observed.items() if token not in validation_counts[col])
                if col == "ad_feat0":
                    test_items.update(observed)

        if validation:
            classes = sum(positive[col].astype(np.uint8) << bit for bit, col in enumerate(CAT_ORDER))
            cat += np.bincount(classes, minlength=16)
            difference = weights["mta"] - weights["linear"]
            for col in MML_PAPER:
                mask = positive[col] & np.isfinite(difference)
                mml_sum[col] += float(difference[mask].sum(dtype=np.float64))
                mml_count[col] += int(mask.sum())
        if index % 16 == 0:
            progress(f"{'Validation' if validation else 'Frozen test'} click scan, batch {index}")

    results = {"rows": rows, "labels": {}, "users": users.summarize(rows, paths=validation)}
    for col, stats in label_stats.items():
        results["labels"][col] = {"rows": rows, **stats, "positive_rate": stats["positive"] / rows}
    if validation:
        for col, pieces in positive_weights.items():
            values = np.concatenate(pieces)
            finite = values[np.isfinite(values)]
            stats = results["labels"][col]
            stats["positive_weights"] = percentiles(finite, LABEL_QUANTILES) | {
                "mean": float(finite.mean()) if finite.size else None, "finite_count": int(finite.size),
            }
            stats["above_1_share_of_positives"] = ratio(stats["above_1"], stats["positive"])
            assert sum(stats[key] for key in ("between_0_and_1", "equal_1", "above_1")) == stats["positive"]
        results["cat_classes"], results["overlap"] = attribution_overlap(cat, rows, results["labels"])
        results["mml"] = {
            col: {"mean": ratio(mml_sum[col], mml_count[col]), "count": mml_count[col], "paper": paper}
            for col, paper in MML_PAPER.items()
        }
        results["feature_concentration"] = feature_concentration(counts, rows)
        return results, counts, users.index.keys()

    common_users = 0
    unseen_clicks = 0
    for token, group in users.index.items():
        if token in validation_users:
            common_users += 1
        else:
            unseen_clicks += int(users.clicks[group])
    oov[USER_ID_COL] = unseen_clicks
    common_items = sum(token in validation_counts["ad_feat0"] for token in test_items)
    results["unique_overlap"] = {
        USER_ID_COL: overlap_summary(len(users.index), len(validation_users), common_users),
        "ad_feat0": overlap_summary(len(test_items), len(validation_counts["ad_feat0"]), common_items),
    }
    results["click_oov"] = {
        col: {"unseen_clicks": int(oov[col]), "rate": float(oov[col] / rows)}
        for col in (USER_ID_COL, *STATIC_COLS)
    }
    return results


def scan_sequences(parquet, *, validation):
    rows = parquet.metadata.num_rows
    summary = {}
    for col in SEQ_COLS + MM_COLS:
        stats = SequenceIntegrity()
        count_tokens = validation and col in SEQ_COLS
        frequencies = Counter()
        for batch in batches(parquet, [col]):
            lengths, values = unpack_lists(batch[col])
            stats.add(lengths, values, numeric=col in MM_COLS)
            if count_tokens:
                frequencies.update(arrow_counts(values))
        summary[col] = stats.summarize(rows)
        if count_tokens:
            slots = summary[col]["slots"]
            assert sum(frequencies.values()) == slots
            ranked = nsmallest(5, frequencies.items(), key=lambda pair: (-pair[1], pair[0] or ""))
            summary[col]["top_5"] = [
                {"token": token, "count": count, "share": ratio(count, slots)}
                for token, count in ranked
            ]
        progress(f"{'Validation' if validation else 'Frozen test'} sequence scan, {col}")
    return summary


def token_matches(values, token, slots):
    if token is None:
        matches = values.is_null()
    else:
        matches = pc.fill_null(pc.equal(values, token), False)
    grid = np.zeros_like(slots)
    grid[slots] = matches.to_numpy(zero_copy_only=False)
    return grid


def identical_rows(lengths, values):
    exact = lengths == SEQ_LEN
    codes = pc.fill_null(pc.dictionary_encode(values).indices, -1).to_numpy()
    if np.all(exact):
        codes = codes.reshape(-1, SEQ_LEN)
    else:
        offsets = np.cumsum(np.maximum(lengths, 0), dtype=np.int64)
        indices = offsets[exact, None] - SEQ_LEN + np.arange(SEQ_LEN)
        codes = codes[indices]
    return int(np.count_nonzero((codes[:, 0] >= 0) & np.all(codes == codes[:, :1], axis=1)))


class PaddingCandidate:
    def __init__(self):
        self.positions = np.zeros(SEQ_LEN, dtype=np.int64)
        self.available = np.zeros(SEQ_LEN, dtype=np.int64)
        self.layout = Counter()
        self.alignment = {col: Counter() for col in SEQ_COLS[1:]}

    def add(self, mask, lengths, positions, slots, sequences, token, top_tokens):
        self.positions += mask[:, :SEQ_LEN].sum(axis=0)
        self.available += slots[SEQ_COLS[0]][:, :SEQ_LEN].sum(axis=0)
        counts = mask.sum(axis=1)
        mixed = (counts > 0) & (counts < lengths)
        head = np.all(mask == (positions < counts[:, None]), axis=1) & mixed
        tail = np.all(mask == ((positions >= (lengths - counts)[:, None]) & slots[SEQ_COLS[0]]), axis=1) & mixed
        self.layout.update(
            slots=int(counts.sum()), rows_with_token=int(np.count_nonzero(counts)),
            all_20_token=int(np.count_nonzero((lengths == SEQ_LEN) & (counts == SEQ_LEN))),
            head_only=int(head.sum()), tail_only=int(tail.sum()),
            scattered=int(np.count_nonzero(mixed & ~(head | tail))),
        )
        for col, stats in self.alignment.items():
            same = token_matches(sequences[col], token, slots[col])
            top = same if token == top_tokens[col] else token_matches(sequences[col], top_tokens[col], slots[col])
            stats.update(
                candidate_positions_with_slot=int(np.count_nonzero(mask & slots[col])),
                same_token_at_candidate_positions=int(np.count_nonzero(mask & same)),
                same_token_outside_candidate_positions=int(np.count_nonzero(~mask & same)),
                own_top1_at_candidate_positions=int(np.count_nonzero(mask & top)),
                own_top1_outside_candidate_positions=int(np.count_nonzero(~mask & top)),
            )

    def summarize(self, rows):
        return {
            **self.layout,
            "row_share_with_token": ratio(self.layout["rows_with_token"], rows),
            "all_20_token_row_share": ratio(self.layout["all_20_token"], rows),
            "positions": [
                {"position": i, "count": count, "available_slots": available, "share": ratio(count, available)}
                for i, (count, available) in enumerate(zip(self.positions.tolist(), self.available.tolist()))
            ],
            "alignment": self.alignment,
        }


def sorted_mode(values):
    # Run starts are generated in chunks to keep the scratch arrays small.
    best_count, best_start, last_start = 0, 0, 0
    stride = 1 << 20
    for end in range(1, values.size, stride):
        batch = values[end - 1:end + stride]
        changes = np.flatnonzero(batch[:-1] != batch[1:]) + end
        if changes.size:
            starts = np.r_[last_start, changes]
            counts = np.diff(starts)
            idx = counts.argmax()
            if counts[idx] > best_count:
                best_count, best_start = int(counts[idx]), starts[idx]
            last_start = changes[-1]
    if values.size - last_start > best_count:
        best_count, best_start = int(values.size - last_start), last_start
    return float(values[best_start]), best_count


def mm_subset(values, selected):
    finite = values[selected]
    if not finite.size:
        return {"finite_count": 0, "min": None, "p50": None, "mode": None, "mode_count": 0, "max": None}
    finite.sort()
    middle = len(finite) // 2
    median = finite[middle] if len(finite) % 2 else (finite[middle - 1] + finite[middle]) / 2
    mode, count = sorted_mode(finite)
    return {
        "finite_count": int(finite.size), "min": float(finite[0]), "p50": float(median),
        "mode": mode, "mode_count": count, "max": float(finite[-1]),
    }


def scan_padding(parquet, summary):
    rows = parquet.metadata.num_rows
    top_tokens = {col: summary[col]["top_5"][0]["token"] for col in SEQ_COLS}
    seq0 = SEQ_COLS[0]
    candidates = dict.fromkeys((PAD_TOKEN, top_tokens[seq0]))
    observations = {token: PaddingCandidate() for token in candidates}
    identical = Counter()
    all_three_pad_rows = 0
    width = max(SEQ_LEN, *(int(length) for col in summary.values() for length in col["length_counts"] if length != "null"))
    positions = np.arange(width)
    # Keep one byte per row position so MM columns can be streamed separately.
    tags = np.empty((rows, width), dtype=np.uint8)
    offset = 0

    for index, batch in enumerate(batches(parquet, SEQ_COLS), 1):
        unpacked = {col: unpack_lists(array) for col, array in batch.items()}
        lengths = {col: data[0] for col, data in unpacked.items()}
        slots = {col: positions < values[:, None] for col, values in lengths.items()}
        sequences = {col: data[1] for col, data in unpacked.items()}
        for col in SEQ_COLS:
            identical[col] += identical_rows(lengths[col], sequences[col])
        pad20 = [
            (lengths[col] == SEQ_LEN) & np.all(token_matches(sequences[col], PAD_TOKEN, slots[col])[:, :SEQ_LEN], axis=1)
            for col in SEQ_COLS
        ]
        all_three_pad_rows += int(np.count_nonzero(np.logical_and.reduce(pad20)))

        next_offset = offset + lengths[seq0].size
        batch_tags = tags[offset:next_offset]
        batch_tags[:] = slots[seq0]
        for bit, (token, observation) in enumerate(observations.items(), 1):
            matches = token_matches(sequences[seq0], token, slots[seq0])
            observation.add(matches, lengths[seq0], positions, slots, sequences, token, top_tokens)
            batch_tags |= matches.astype(np.uint8) << bit
        offset = next_offset
        if index % 16 == 0:
            progress(f"Validation padding scan, batch {index}")

    result = {
        "all_three_pad_rows": all_three_pad_rows, "all_three_pad_share": ratio(all_three_pad_rows, rows),
        "candidates": [
            {"token": token, "is_pad_token": token == PAD_TOKEN, "is_ad_feat0_top1": token == top_tokens[seq0],
             **observation.summarize(rows), "mm": {}}
            for token, observation in observations.items()
        ],
    }
    for col, count in identical.items():
        summary[col]["all_20_identical"] = count
        summary[col]["all_20_identical_row_share"] = ratio(count, rows)
    for candidate in result["candidates"]:
        if candidate["is_ad_feat0_top1"]:
            assert candidate["slots"] == summary[seq0]["top_5"][0]["count"]
    return result, tags


def scan_mm(parquet, col, summary, candidates, row_tags):
    values = np.empty(summary["slots"], dtype=np.float64)
    membership = np.empty(values.size, dtype=np.uint8)
    positions = np.arange(row_tags.shape[1])
    row_offset = slot_offset = 0
    for batch in batches(parquet, [col]):
        lengths, flattened = unpack_lists(batch[col])
        slots = positions < lengths[:, None]
        next_row = row_offset + lengths.size
        next_slot = slot_offset + len(flattened)
        values[slot_offset:next_slot] = flattened.to_numpy(zero_copy_only=False)
        membership[slot_offset:next_slot] = row_tags[row_offset:next_row][slots]
        row_offset, slot_offset = next_row, next_slot
    assert slot_offset == values.size
    finite = np.isfinite(values)
    comparable = (membership & 1) != 0
    unaligned = int(comparable.size - comparable.sum())
    for bit, candidate in enumerate(candidates, 1):
        at_candidate = (membership & (1 << bit)) != 0
        candidate["mm"][col] = {
            "at_candidate": mm_subset(values, finite & at_candidate),
            "other_aligned": mm_subset(values, finite & comparable & ~at_candidate),
            "unaligned_slots": unaligned,
        }
    summary["finite_quantiles"] = percentiles(values if finite.all() else values[finite], MM_QUANTILES, overwrite=True)
    progress(f"Computed exact validation quantiles and modes for {col}")


def overlap_summary(test_size, validation_size, common):
    return {"validation_unique": validation_size, "test_unique": test_size, "intersection": common,
            "test_overlap_rate": ratio(common, test_size)}


def attribution_overlap(cat, rows, labels):
    assert cat.sum() == rows
    classes = np.arange(16)
    present = {col: (classes & (1 << bit)) != 0 for bit, col in enumerate(CAT_ORDER)}
    table = {
        metric: {row: {} for row in LABEL_COLS}
        for metric in ("conditional_probability", "jaccard")
    }
    for row in LABEL_COLS:
        assert cat[present[row]].sum() == labels[row]["positive"]
        for col in LABEL_COLS:
            shared = int(cat[present[row] & present[col]].sum())
            table["conditional_probability"][row][col] = ratio(shared, labels[row]["positive"])
            table["jaccard"][row][col] = ratio(shared, int(cat[present[row] | present[col]].sum()))
    return [{"class": i, "count": count, "share": count / rows} for i, count in enumerate(cat.tolist())], table


def feature_concentration(counts, rows):
    results = {}
    for col, frequencies in counts.items():
        assert sum(frequencies.values()) == rows
        ranked = np.fromiter(frequencies.values(), dtype=np.int64, count=len(frequencies))
        ranked.sort()
        cumulative = ranked[::-1][:max(TOP_K)].cumsum()
        results[col] = {
            "unique": len(frequencies), "null_clicks": int(frequencies[None]),
            "top_k": {
                str(k): {"clicks": int(cumulative[min(k, len(ranked)) - 1]),
                         "coverage": float(cumulative[min(k, len(ranked)) - 1] / rows)}
                for k in TOP_K
            },
        }
    return results


def table(headers, rows):
    def row(cells):
        return "| " + " | ".join(map(str, cells)) + " |"

    return "\n".join([row(headers), row(["---"] * len(headers)), *(row(cells) for cells in rows)])


def pct(value):
    return f"{100 * value:.8f}%" if value is not None else "—"


def number(value):
    return f"{value:.11g}" if value is not None else "—"


def code(value):
    return f"`{value}`" if value is not None else "—"


def vocab_report(stats):
    vocabs, validation, test = (stats[key] for key in ("vocabs", "validation", "frozen_test"))
    matching = sum(vocabs[col]["id_0"] == PAD_TOKEN and vocabs[col]["pad_id"] == 0 for col in USER_COLS + AD_COLS)
    user_vocab = vocabs[USER_ID_COL]
    val_clicks = validation["users"]["pad_token_clicks"]
    test_clicks = test["users"]["pad_token_clicks"]
    interpretation = ""
    if user_vocab["id_0"] == PAD_TOKEN:
        interpretation = (
            f" User ID 0 is the shared sentinel. It appears on {val_clicks:,} validation clicks and "
            f"{test_clicks:,} frozen test clicks. Those clicks are grouped by the raw token in user statistics."
        )
    return [
        "## 1. Vocab ID audit",
        f"{matching} of {len(USER_COLS + AD_COLS)} feature vocabs map `{PAD_TOKEN}` to ID 0. "
        f"User ID 0 maps to {code(user_vocab['id_0'])}.{interpretation}",
        table(
            ("Vocab", "Entries", "Max ID", "ID 0 token", "ID 1 token", f"`{PAD_TOKEN}` ID"),
            ((code(col), f"{v['entries']:,}", f"{v['max_id']:,}", code(v["id_0"]), code(v["id_1"]), v["pad_id"])
             for col, v in vocabs.items()),
        ),
    ]


def attribution_report(validation, test, cat_reference):
    labels = validation["labels"]
    test_labels = test["labels"]
    weight_keys = ("min", "p10", "p25", "p50", "p75", "p90", "p99", "max", "mean")
    blocks = [
        "## 2. Attribution labels and weights",
        "Positives use `weight > 0`. Numeric nulls, NaNs and infinities are counted separately. "
        "Weight quantiles and the MML difference use finite values.",
        table(
            ("Day", "Target", "Rows", "Positives", "Positive rate", "Negative weights", "None", "NaN", "Inf"),
            ((day, col, f"{r['rows']:,}", f"{r['positive']:,}", pct(r["positive_rate"]),
              *(f"{r[key]:,}" for key in ("negative", "none", "nan", "inf")))
             for day, records in (("Validation", labels), ("Frozen test", test_labels)) for col, r in records.items()),
        ),
        table(
            ("Target", "Frozen test − validation (percentage points)"),
            ((col, f"{(test_labels[col]['positive_rate'] - labels[col]['positive_rate']) * 100:+.8f}") for col in LABEL_COLS),
        ),
        "### Validation positive weights",
        table(
            ("Target", *weight_keys),
            ((col, *(number(r["positive_weights"][key]) for key in weight_keys)) for col, r in labels.items()),
        ),
        table(
            ("Target", "0 < w < 1", "w = 1", "w > 1", "w > 1 among positives"),
            ((col, *(f"{r[key]:,}" for key in ("between_0_and_1", "equal_1", "above_1")),
              pct(r["above_1_share_of_positives"])) for col, r in labels.items()),
        ),
    ]
    for key, title in (
        ("conditional_probability", "Conditional overlap P(column positive given row positive)"),
        ("jaccard", "Jaccard similarity"),
    ):
        matrix = validation["overlap"][key]
        blocks += [
            f"### {title}",
            table(("Row / column", *LABEL_COLS), ((row, *(pct(matrix[row][col]) for col in LABEL_COLS)) for row in LABEL_COLS)),
        ]

    blocks += [
        "### CAT class distribution",
        f"PyMAL bit order from low to high is {', '.join(map(code, cat_reference['bit_order']))}, "
        f"verified in `{cat_reference['source']}:{cat_reference['line']}` in the local checkout.",
        table(
            ("Class", "Clicks", "Share", "Frequency"),
            ((r["class"], f"{r['count']:,}", pct(r["share"]),
              "**Empty**" if r["count"] == 0 else "**< 0.01%**" if r["share"] < 0.0001 else "")
             for r in validation["cat_classes"]),
        ),
        "### MML on validation",
        f"Mean `mta - linear` on positive clicks, with the comparison values from [MAC Appendix B]({PAPER}#A2).",
        table(
            ("Positive target", "Clicks with finite difference", "Validation mean", "Paper mean"),
            ((col, f"{r['count']:,}", number(r["mean"]), f"{r['paper']:+.2f}") for col, r in validation["mml"].items()),
        ),
    ]
    return blocks


def user_report(validation, test):
    days = (("Validation", validation["users"]), ("Frozen test", test["users"]))
    click_keys = ("min", "p50", "p75", "p90", "p95", "p99", "max", "mean")
    return [
        "## 3. User activity, GAUC coverage and conversion paths",
        table(
            ("Day", "Unique users", "Null user-ID clicks", *click_keys),
            ((day, f"{u['unique']:,}", f"{u['null_user_clicks']:,}", *(number(u["clicks_per_user"][key]) for key in click_keys))
             for day, u in days),
        ),
        "GAUC eligibility requires at least one positive click and one nonpositive click for the same target and user in the day. "
        "Covered clicks include every click from eligible users. Frozen test coverage is an aggregate eligibility check.",
        table(
            ("Day", "Target", "Valid users", "Share of users", "Covered clicks", "Share of clicks"),
            ((day, col, f"{r['valid_users']:,}", pct(r["user_share"]), f"{r['valid_clicks']:,}", pct(r["click_share"]))
             for day, u in days for col, r in u["gauc_coverage"].items()),
        ),
        "### Validation conversion path complexity",
        f"Users with at least one `last` positive are grouped by `linear_pos_cnt / last_pos_cnt`. "
        f"Clicks are all validation clicks from users in each bucket. A ratio of 1 is the single-click conversion proxy. "
        f"The additional bucket checks whether any users fall below 1. [MAC §6.2.2]({PAPER}#S6.SS2.SSS2)",
        table(
            ("Path ratio", "Users", "Clicks"),
            ((bucket, f"{r['users']:,}", f"{r['clicks']:,}") for bucket, r in validation["users"]["path_complexity"].items()),
        ),
    ]


def sequence_report(validation, test):
    val_sequences, test_sequences = validation["sequences"], test["sequences"]
    padding = validation["padding"]
    blocks = [
        "## 4. Sequence padding and multimodal integrity",
        "Lengths are counts of list rows and `None` counts null elements inside lists.",
        table(
            ("Day", "Column", "Length distribution", "Slots", "None elements"),
            ((day, code(col), ", ".join(f"{length} = {count:,}" for length, count in r["length_counts"].items()),
              f"{r['slots']:,}", f"{r['none']:,}")
             for day, sequences in (("Validation", val_sequences), ("Frozen test", test_sequences))
             for col, r in sequences.items()),
        ),
        "### Validation top five sequence tokens",
        table(
            ("Column", "Rank", "Token", "Slots", "Share of all slots in column"),
            ((code(col), rank, code(r["token"]), f"{r['count']:,}", pct(r["share"]))
             for col in SEQ_COLS for rank, r in enumerate(val_sequences[col]["top_5"], 1)),
        ),
        f"All three sequence columns contain 20 copies of the vocab ID 0 token `{PAD_TOKEN}` on "
        f"{padding['all_three_pad_rows']:,} validation rows ({pct(padding['all_three_pad_share'])}).",
        table(
            ("Validation column", "Rows with 20 identical non-null tokens", "Share of rows"),
            ((code(col), f"{val_sequences[col]['all_20_identical']:,}", pct(val_sequences[col]["all_20_identical_row_share"]))
             for col in SEQ_COLS),
        ),
    ]
    for candidate in padding["candidates"]:
        roles = [role for flag, role in (("is_pad_token", "vocab ID 0 token"), ("is_ad_feat0_top1", "ad_feat0_seq top token"))
                 if candidate[flag]]
        slots = candidate["slots"]
        fully_aligned = all(r["same_token_at_candidate_positions"] == slots and r["same_token_outside_candidate_positions"] == 0
                            for r in candidate["alignment"].values())
        zero_multimodal = all(r["finite_count"] == slots and r["min"] == r["max"] == 0
                              for r in (group["at_candidate"] for group in candidate["mm"].values()))
        blocks += [
            f"### Candidate {code(candidate['token'])} ({' and '.join(roles)})",
            f"{candidate['slots']:,} validation slots contain this token. It occurs on {candidate['rows_with_token']:,} rows "
            f"({pct(candidate['row_share_with_token'])}), including {candidate['all_20_token']:,} full length-20 rows "
            f"({pct(candidate['all_20_token_row_share'])}). Head, tail and scattered counts below cover partially filled rows.",
        ]
        if slots and slots == SEQ_LEN * candidate["all_20_token"] and fully_aligned and zero_multimodal:
            blocks.append(
                f"`{candidate['token']}` marks empty purchase histories in the observed data. Every occurrence fills "
                "the entire sequence, aligns across all three categorical columns and has zero in both multimodal columns."
            )
        blocks += [
            table(
                ("Head only", "Tail only", "Scattered"),
                [tuple(f"{candidate[key]:,}" for key in ("head_only", "tail_only", "scattered"))],
            ),
            table(
                ("Zero-based position", "Occurrences", "Available slots", "Rate"),
                ((r["position"], f"{r['count']:,}", f"{r['available_slots']:,}", pct(r["share"]))
                 for r in candidate["positions"]),
            ),
            table(
                ("Other sequence", "Slots at candidate positions", "Same token at candidate", "Same token elsewhere",
                 "Own top token at candidate", "Own top token elsewhere"),
                ((code(col), *(f"{r[key]:,}" for key in (
                    "candidate_positions_with_slot", "same_token_at_candidate_positions", "same_token_outside_candidate_positions",
                    "own_top1_at_candidate_positions", "own_top1_outside_candidate_positions")))
                 for col, r in candidate["alignment"].items()),
            ),
            "Multimodal summaries use finite values at aligned row positions. If modes tie, the smallest value is reported.",
            table(
                ("Column", "Positions", "Finite values", "Min", "Median", "Mode", "Mode count", "Max", "Unaligned slots"),
                ((code(col), label, f"{r['finite_count']:,}", number(r["min"]), number(r["p50"]), number(r["mode"]),
                  f"{r['mode_count']:,}", number(r["max"]), f"{groups['unaligned_slots']:,}")
                 for col, groups in candidate["mm"].items()
                 for label, r in (("Candidate", groups["at_candidate"]), ("Other aligned", groups["other_aligned"]))),
            ),
        ]

    mm_keys = ("min", "p01", "p05", "p50", "p95", "p99", "max")
    return blocks + [
        "### Multimodal value integrity",
        "Numeric nulls and NaNs are disjoint. The outside-range count includes infinities. "
        "Validation quantiles use all finite values from the respective column.",
        table(
            ("Day", "Column", "Slots", "None", "NaN", "Inf", "Outside [−1, 1]"),
            ((day, code(col), *(f"{sequences[col][key]:,}" for key in ("slots", "none", "nan", "inf", "outside_unit_range")))
             for day, sequences in (("Validation", val_sequences), ("Frozen test", test_sequences)) for col in MM_COLS),
        ),
        table(
            ("Validation column", *mm_keys),
            ((code(col), *(number(val_sequences[col]["finite_quantiles"][key]) for key in mm_keys)) for col in MM_COLS),
        ),
    ]


def concentration_report(validation, test):
    return [
        "## 5. Feature concentration and day-to-day drift",
        "Validation click coverage is cumulative. When a column has fewer than K categories, top-K covers the entire column.",
        table(
            ("Feature", "Validation unique", "Null clicks", *(f"Top {k:,}" for k in TOP_K)),
            ((code(col), f"{r['unique']:,}", f"{r['null_clicks']:,}", *(pct(r["top_k"][str(k)]["coverage"]) for k in TOP_K))
             for col, r in validation["feature_concentration"].items()),
        ),
        "Overlap divides the exact intersection by distinct frozen test values. `ad_feat0` is the item key for this check.",
        table(
            ("Key", "Validation unique", "Frozen test unique", "Intersection", "Share of frozen test unique"),
            ((code(col), f"{r['validation_unique']:,}", f"{r['test_unique']:,}", f"{r['intersection']:,}", pct(r["test_overlap_rate"]))
             for col, r in test["unique_overlap"].items()),
        ),
        "Click OOV means the frozen test click's raw token did not occur on validation day. "
        "The denominator is all frozen test clicks for each key.",
        table(
            ("Key", "Unseen frozen test clicks", "Click OOV rate"),
            ((code(col), f"{r['unseen_clicks']:,}", pct(r["rate"])) for col, r in test["click_oov"].items()),
        ),
    ]


def render_report(stats):
    validation, test = stats["validation"], stats["frozen_test"]
    run = stats["execution"]
    blocks = [
        "# Phase 1 EDA",
        f"Validation `{VAL}` contains {validation['rows']:,} clicks. Frozen test `{TEST}` contains {test['rows']:,} clicks.",
        "All feature selection, threshold tuning and hyperparameter tuning use validation exclusively. "
        "Phase 1 uses frozen test only for aggregate integrity and distribution-drift checks. "
        "[Frozen evaluation protocol](../configs/eval_protocol.yaml)",
        f"Runtime was {run['runtime_seconds']:.3f} seconds and peak RSS was {run['peak_rss_mib']:.2f} MiB "
        f"using Arrow batches of at most {run['batch_size']:,} rows. [Machine-readable stats](../results/eda_phase1_stats.json)",
        *vocab_report(stats),
        *attribution_report(validation, test, stats["cat_reference"]),
        *user_report(validation, test),
        *sequence_report(validation, test),
        *concentration_report(validation, test),
    ]
    return "\n\n".join(blocks) + "\n"


def main():
    started = perf_counter()
    cat_reference = verify_cat_order()
    progress("Auditing MAC vocabularies")
    vocabs = audit_vocabs()
    progress(f"Audited {len(vocabs)} vocabularies")

    with pq.ParquetFile(ROOT / VAL) as validation:
        val_stats, val_counts, val_users = scan_clicks(validation)
    progress(f"Scanned {val_stats['rows']:,} validation clicks")
    with pq.ParquetFile(ROOT / TEST) as test:
        test_stats = scan_clicks(test, validation_counts=val_counts, validation_users=val_users)
        del val_counts, val_users
        progress(f"Scanned {test_stats['rows']:,} frozen test clicks")
        test_stats["sequences"] = scan_sequences(test, validation=False)
    with pq.ParquetFile(ROOT / VAL) as validation:
        val_stats["sequences"] = scan_sequences(validation, validation=True)
    with pq.ParquetFile(ROOT / VAL) as validation:
        val_stats["padding"], row_tags = scan_padding(validation, val_stats["sequences"])
    for col in MM_COLS:
        with pq.ParquetFile(ROOT / VAL) as validation:
            scan_mm(validation, col, val_stats["sequences"][col], val_stats["padding"]["candidates"], row_tags)

    progress("Completed full-shard analysis")
    stats = {
        "execution": {"batch_size": BATCH_SIZE, "runtime_seconds": perf_counter() - started,
                      "peak_rss_mib": peak_rss_mib()},
        "cat_reference": cat_reference,
        "vocabs": vocabs,
        "validation": val_stats,
        "frozen_test": test_stats,
    }
    outputs = {
        ROOT / "results/eda_phase1_stats.json": json.dumps(stats, indent=2, allow_nan=False) + "\n",
        ROOT / "reports/PHASE1_EDA_REPORT.md": render_report(stats),
    }
    for path, content in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    print(f"Runtime {stats['execution']['runtime_seconds']:.3f} s | Peak RSS {stats['execution']['peak_rss_mib']:.2f} MiB",
          flush=True)


if __name__ == "__main__":
    main()
