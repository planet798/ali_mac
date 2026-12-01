"""Column names and sequence layout for the MAC dataset."""

USER_ID_COL = "user_id"
USER_COLS = [f"user_feat{i}" for i in range(6)]
AD_COLS = [f"ad_feat{i}" for i in range(6)] + [f"context_feat{i}" for i in range(4)]
SEQ_COLS = [f"ad_feat{i}_seq" for i in range(3)]
MM_COLS = ["mm_feat0_seq", "mm_feat1_seq"]
LABEL_COLS = ["last", "first", "mta", "linear"]
CAT_VIEW_CLASSES = {"cartesian": 16, "cartesian9": 9}
SEQ_TO_AD_COL = dict(zip(SEQ_COLS, AD_COLS[:3]))
SEQ_LEN = 20
PAD_TOKEN = "f0661c2a7c52"
ALL_COLS = [USER_ID_COL, *USER_COLS, *AD_COLS, *SEQ_COLS, *MM_COLS, *LABEL_COLS]
