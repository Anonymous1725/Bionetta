pragma circom 2.1.6;

include "../activation/includes.circom";
include "../tools.circom";
include "../../float/float.circom";

// PREC AFTER LAYER = 3*LOWEST_PREC
// Constraints (LENTH_IN / FILTER_IN)^2 * hidden size * 261

template EDLightConv2D(LENGTH_IN, CHANNELS_IN, FILTER_IN, FILTER_OUT, HIDDEN_SIZE, CHANNELS_OUT, LOWEST_PREC, PREC_IN, SHIFT, W1, W2, b1, b2, multiplier1, adder1, multiplier2, adder2) {
    var FILTER_NUM = LENGTH_IN \ FILTER_IN;
    var LENGTH_OUT = FILTER_OUT * FILTER_NUM;
    var FFC_IN = FILTER_IN * FILTER_IN * CHANNELS_IN;
    var FFC_OUT = FILTER_OUT * FILTER_OUT * CHANNELS_OUT;
    var PREC_CUT = 2 * LOWEST_PREC + PREC_IN;

    signal input inp[CHANNELS_IN][LENGTH_IN][LENGTH_IN];

    signal output out[CHANNELS_OUT][LENGTH_OUT][LENGTH_OUT];

    component mlp1[FILTER_NUM][FILTER_NUM];
    component activation[FILTER_NUM][FILTER_NUM];
    component mlp2[FILTER_NUM][FILTER_NUM];

    for (var r1 = 0; r1 < FILTER_NUM; r1++) {
        for (var r2 = 0; r2 < FILTER_NUM; r2++) { 
            mlp1[r1][r2] = DenseWithBN(FFC_IN, HIDDEN_SIZE, W1[r1][r2], b1[r1][r2], multiplier1[r1][r2], adder1[r1][r2]);
            for (var i = 0; i < CHANNELS_IN; i++) {
                for (var j = 0; j < FILTER_IN; j++) {
                    for (var k = 0; k < FILTER_IN; k++) {
                        mlp1[r1][r2].inp[k * CHANNELS_IN + j * FILTER_IN * CHANNELS_IN + i] <== inp[i][j + r1 * FILTER_IN][k + r2 * FILTER_IN];
                    }
                }
            }

            //use SHIFT = 253 for ReLU
            activation[r1][r2] = VectorLeakyReLUwithCutPrecision(HIDDEN_SIZE, LOWEST_PREC, PREC_CUT, SHIFT);
            activation[r1][r2].inp <== mlp1[r1][r2].out;
            mlp2[r1][r2] = DenseWithBN(HIDDEN_SIZE, FFC_OUT, W2[r1][r2], b2[r1][r2], multiplier2[r1][r2], adder2[r1][r2]);
            mlp2[r1][r2].inp <== activation[r1][r2].out;

            for (var i = 0; i < CHANNELS_OUT; i++) {
                for (var j = 0; j < FILTER_OUT; j++) {
                    for (var k = 0; k < FILTER_OUT; k++) {
                        out[i][r1*FILTER_OUT+j][r2*FILTER_OUT+k] <== mlp2[r1][r2].out[i + CHANNELS_OUT * j * FILTER_OUT + k * CHANNELS_OUT];
                    }
                }
            }
        }
    }
}

// PREC AFTER LAYER = 3*LOWEST_PREC
// Constraints (LENTH_IN / FILTER_IN)^2 * hidden size * 263
template EDLightConv2D_ReLU6(LENGTH_IN, CHANNELS_IN, FILTER_IN, FILTER_OUT, HIDDEN_SIZE, CHANNELS_OUT, LOWEST_PREC, PREC_IN, W1, W2, b1, b2, multiplier1, adder1, multiplier2, adder2) {
    var FILTER_NUM = LENGTH_IN \ FILTER_IN;
    var LENGTH_OUT = FILTER_OUT * FILTER_NUM;
    var FFC_IN = FILTER_IN * FILTER_IN * CHANNELS_IN;
    var FFC_OUT = FILTER_OUT * FILTER_OUT * CHANNELS_OUT;
    var PREC_CUT = 2 * LOWEST_PREC + PREC_IN;

    signal input inp[CHANNELS_IN][LENGTH_IN][LENGTH_IN];

    signal output out[CHANNELS_OUT][LENGTH_OUT][LENGTH_OUT];

    component mlp1[FILTER_NUM][FILTER_NUM];
    component activation[FILTER_NUM][FILTER_NUM];
    component mlp2[FILTER_NUM][FILTER_NUM];

    for (var r1 = 0; r1 < FILTER_NUM; r1++) {
        for (var r2 = 0; r2 < FILTER_NUM; r2++) { 
            mlp1[r1][r2] = DenseWithBN(FFC_IN, HIDDEN_SIZE, W1[r1][r2], b1[r1][r2], multiplier1[r1][r2], adder1[r1][r2]);
            for (var i = 0; i < CHANNELS_IN; i++) {
                for (var j = 0; j < FILTER_IN; j++) {
                    for (var k = 0; k < FILTER_IN; k++) {
                        mlp1[r1][r2].inp[k * CHANNELS_IN + j * FILTER_IN * CHANNELS_IN + i] <== inp[i][j + r1 * FILTER_IN][k + r2 * FILTER_IN];
                    }
                }
            }

            activation[r1][r2] = VectorReLU6withCutPrecision(HIDDEN_SIZE, LOWEST_PREC, PREC_CUT);
            activation[r1][r2].inp <== mlp1[r1][r2].out;
            mlp2[r1][r2] = DenseWithBN(HIDDEN_SIZE, FFC_OUT, W2[r1][r2], b2[r1][r2], multiplier2[r1][r2], adder2[r1][r2]);
            mlp2[r1][r2].inp <== activation[r1][r2].out;

            for (var i = 0; i < CHANNELS_OUT; i++) {
                for (var j = 0; j < FILTER_OUT; j++) {
                    for (var k = 0; k < FILTER_OUT; k++) {
                        out[i][r1*FILTER_OUT+j][r2*FILTER_OUT+k] <== mlp2[r1][r2].out[i + CHANNELS_OUT * j * FILTER_OUT + k * CHANNELS_OUT];
                    }
                }
            }
        }
    }
}

// PREC AFTER LAYER = 3*LOWEST_PREC
// Constraints (LENTH_IN / FILTER_IN)^2 * hidden size * 262
template EDLightConv2D_HardSigmoid(LENGTH_IN, CHANNELS_IN, FILTER_IN, FILTER_OUT, HIDDEN_SIZE, CHANNELS_OUT, LOWEST_PREC, PREC_IN, W1, W2, b1, b2, multiplier1, adder1, multiplier2, adder2) {
    var FILTER_NUM = LENGTH_IN \ FILTER_IN;
    var LENGTH_OUT = FILTER_OUT * FILTER_NUM;
    var FFC_IN = FILTER_IN * FILTER_IN * CHANNELS_IN;
    var FFC_OUT = FILTER_OUT * FILTER_OUT * CHANNELS_OUT;
    var PREC_CUT = 2 * LOWEST_PREC + PREC_IN;

    signal input inp[CHANNELS_IN][LENGTH_IN][LENGTH_IN];

    signal output out[CHANNELS_OUT][LENGTH_OUT][LENGTH_OUT];

    component mlp1[FILTER_NUM][FILTER_NUM];
    component activation[FILTER_NUM][FILTER_NUM];
    component mlp2[FILTER_NUM][FILTER_NUM];

    for (var r1 = 0; r1 < FILTER_NUM; r1++) {
        for (var r2 = 0; r2 < FILTER_NUM; r2++) { 
            mlp1[r1][r2] = DenseWithBN(FFC_IN, HIDDEN_SIZE, W1[r1][r2], b1[r1][r2], multiplier1[r1][r2], adder1[r1][r2]);
            for (var i = 0; i < CHANNELS_IN; i++) {
                for (var j = 0; j < FILTER_IN; j++) {
                    for (var k = 0; k < FILTER_IN; k++) {
                        mlp1[r1][r2].inp[k * CHANNELS_IN + j * FILTER_IN * CHANNELS_IN + i] <== inp[i][j + r1 * FILTER_IN][k + r2 * FILTER_IN];
                    }
                }
            }

            activation[r1][r2] = VectorHardSigmoidwithCutPrecision(HIDDEN_SIZE, LOWEST_PREC, PREC_CUT);
            activation[r1][r2].inp <== mlp1[r1][r2].out;
            mlp2[r1][r2] = DenseWithBN(HIDDEN_SIZE, FFC_OUT, W2[r1][r2], b2[r1][r2], multiplier2[r1][r2], adder2[r1][r2]);
            mlp2[r1][r2].inp <== activation[r1][r2].out;

            for (var i = 0; i < CHANNELS_OUT; i++) {
                for (var j = 0; j < FILTER_OUT; j++) {
                    for (var k = 0; k < FILTER_OUT; k++) {
                        out[i][r1*FILTER_OUT+j][r2*FILTER_OUT+k] <== mlp2[r1][r2].out[i + CHANNELS_OUT * j * FILTER_OUT + k * CHANNELS_OUT];
                    }
                }
            }
        }
    }
}

// PREC AFTER LAYER = 3*LOWEST_PREC 
// Constraints (LENTH_IN / FILTER_IN)^2 * hidden size * 523
template EDLightConv2D_HardSwish(LENGTH_IN, CHANNELS_IN, FILTER_IN, FILTER_OUT, HIDDEN_SIZE, CHANNELS_OUT, LOWEST_PREC, PREC_IN, W1, W2, b1, b2, multiplier1, adder1, multiplier2, adder2) {
    var FILTER_NUM = LENGTH_IN \ FILTER_IN;
    var LENGTH_OUT = FILTER_OUT * FILTER_NUM;
    var FFC_IN = FILTER_IN * FILTER_IN * CHANNELS_IN;
    var FFC_OUT = FILTER_OUT * FILTER_OUT * CHANNELS_OUT;
    var PREC_CUT = 2 * LOWEST_PREC + PREC_IN;

    signal input inp[CHANNELS_IN][LENGTH_IN][LENGTH_IN];

    signal output out[CHANNELS_OUT][LENGTH_OUT][LENGTH_OUT];

    component mlp1[FILTER_NUM][FILTER_NUM];
    component activation[FILTER_NUM][FILTER_NUM];
    component mlp2[FILTER_NUM][FILTER_NUM];

    for (var r1 = 0; r1 < FILTER_NUM; r1++) {
        for (var r2 = 0; r2 < FILTER_NUM; r2++) { 
            mlp1[r1][r2] = DenseWithBN(FFC_IN, HIDDEN_SIZE, W1[r1][r2], b1[r1][r2], multiplier1[r1][r2], adder1[r1][r2]);
            for (var i = 0; i < CHANNELS_IN; i++) {
                for (var j = 0; j < FILTER_IN; j++) {
                    for (var k = 0; k < FILTER_IN; k++) {
                        mlp1[r1][r2].inp[k * CHANNELS_IN + j * FILTER_IN * CHANNELS_IN + i] <== inp[i][j + r1 * FILTER_IN][k + r2 * FILTER_IN];
                    }
                }
            }

            activation[r1][r2] = VectorHardSwishwithCutPrecision(HIDDEN_SIZE, LOWEST_PREC, PREC_CUT);
            activation[r1][r2].inp <== mlp1[r1][r2].out;
            mlp2[r1][r2] = DenseWithBN(HIDDEN_SIZE, FFC_OUT, W2[r1][r2], b2[r1][r2], multiplier2[r1][r2], adder2[r1][r2]);
            mlp2[r1][r2].inp <== activation[r1][r2].out;

            for (var i = 0; i < CHANNELS_OUT; i++) {
                for (var j = 0; j < FILTER_OUT; j++) {
                    for (var k = 0; k < FILTER_OUT; k++) {
                        out[i][r1*FILTER_OUT+j][r2*FILTER_OUT+k] <== mlp2[r1][r2].out[i + CHANNELS_OUT * j * FILTER_OUT + k * CHANNELS_OUT];
                    }
                }
            }
        }
    }
}

template LookupEDLightConv2D(LENGTH_IN, CHANNELS_IN, FILTER_IN, FILTER_OUT, HIDDEN_SIZE, CHANNELS_OUT, LOWEST_CHUNK, CHUNK_IN, CHUNK_SIZE, W1, W2, b1, b2, multiplier1, adder1, multiplier2, adder2) {
    var FILTER_NUM = LENGTH_IN \ FILTER_IN;
    var LENGTH_OUT = FILTER_OUT * FILTER_NUM;
    var FFC_IN = FILTER_IN * FILTER_IN * CHANNELS_IN;
    var FFC_OUT = FILTER_OUT * FILTER_OUT * CHANNELS_OUT;
    var CHUNK_CUT = 2 * LOWEST_CHUNK + CHUNK_IN;

    signal input inp[CHANNELS_IN][LENGTH_IN][LENGTH_IN];

    signal output out[CHANNELS_OUT][LENGTH_OUT][LENGTH_OUT];

    component mlp1[FILTER_NUM][FILTER_NUM];
    component activation[FILTER_NUM][FILTER_NUM];
    component mlp2[FILTER_NUM][FILTER_NUM];

    for (var r1 = 0; r1 < FILTER_NUM; r1++) {
        for (var r2 = 0; r2 < FILTER_NUM; r2++) { 
            mlp1[r1][r2] = DenseWithBN(FFC_IN, HIDDEN_SIZE, W1[r1][r2], b1[r1][r2], multiplier1[r1][r2], adder1[r1][r2]);
            for (var i = 0; i < CHANNELS_IN; i++) {
                for (var j = 0; j < FILTER_IN; j++) {
                    for (var k = 0; k < FILTER_IN; k++) {
                        mlp1[r1][r2].inp[k * CHANNELS_IN + j * FILTER_IN * CHANNELS_IN + i] <== inp[i][j + r1 * FILTER_IN][k + r2 * FILTER_IN];
                    }
                }
            }

            activation[r1][r2] = VectorLookupReLU(HIDDEN_SIZE, LOWEST_CHUNK, CHUNK_CUT, CHUNK_SIZE);
            activation[r1][r2].inp <== mlp1[r1][r2].out;
            mlp2[r1][r2] = DenseWithBN(HIDDEN_SIZE, FFC_OUT, W2[r1][r2], b2[r1][r2], multiplier2[r1][r2], adder2[r1][r2]);
            mlp2[r1][r2].inp <== activation[r1][r2].out;

            // for (var i = 0; i < HIDDEN_SIZE; i++) {
            //     for (var j = 0; j < 253 \ CHUNK_SIZE; j++) {
            //         chunks[(r1 * FILTER_NUM * HIDDEN_SIZE + r2 * HIDDEN_SIZE + i) * (253 \ CHUNK_SIZE) + j] <== activation[r1][r2].chunks[i * (253 \ CHUNK_SIZE) + j];
            //     }
            // }

            for (var i = 0; i < CHANNELS_OUT; i++) {
                for (var j = 0; j < FILTER_OUT; j++) {
                    for (var k = 0; k < FILTER_OUT; k++) {
                        out[i][r1*FILTER_OUT+j][r2*FILTER_OUT+k] <== mlp2[r1][r2].out[i + CHANNELS_OUT * j * FILTER_OUT + k * CHANNELS_OUT];
                    }
                }
            }
        }
    }
}
