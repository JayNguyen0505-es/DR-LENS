"""Fixed settings of the study. Change them only for new experiments."""

# Source cut-points of the frozen graders, fitted on source validation images.
SOURCE_CUTS = {
    "convnextv2": [0.6202357411384583, 1.6965059638023376, 2.304821491241455, 3.3917046785354614],
    "ensemble": [0.7261730376631021, 1.6182465329766273, 2.4272446632385254, 3.2538971304893494],
}

# Penalty grids.
C_GRID = [0.001, 0.01, 0.1, 1.0]            # unanchored head
ALPHA_GRID = [0.0001, 0.001, 0.01, 0.1]     # ridge strength of the anchored and CORN heads
TAU_GRID = [0.5, 2.0]                       # width of the source anchor
CORN_LAMBDA_GRID = [1.0, 10.0, 100.0]       # shrinkage of the boundary-specific deviations

LINK_SCALE = 0.5
INNER_FOLDS = 3
DECODER_BOOTSTRAPS = 16

# Lesion-dependence test.
PERMUTATIONS = 200
SCORE_BIN = 8
SHIFT_P = 0.05
MIN_GRADE_CHANGE = 0.05
THRESHOLD_MOVE = 0.15

# LENS-Ensemble gates and blend.
LABEL_FLOOR = 80
BLEND_P = 0.20
BLEND_WEIGHTS = [0.0, 0.5, 1.0]

# LENS-Safe.
FIRST_PROTECTED_GRADE = 3

# Evaluation protocol.
BUDGETS = [10, 20, 40, 80, 160, "full"]
REPEATS = 20
OUTER_FOLDS = 5
BOOTSTRAPS = 2000
