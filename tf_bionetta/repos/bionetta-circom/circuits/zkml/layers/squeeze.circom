pragma circom 2.1.6;

include "./simple_layers.circom";

// PREC AFTER LAYER = 3*LOWEST_PREC + PREC_IN
// SHIFT = 0 if ReLU is used
// if SHIFT != 0 if LeakyReLU is used with exactly that SHIFT parameter
template SqueezeAndExcitation(WIDTH, HEIGHT, CHANNELS, HIDDEN_SIZE, LOWEST_PREC, PREC_IN, SHIFT, W1, W2, b1, b2, multiplier1, adder1, multiplier2, adder2) {
    var WH = WIDTH * HEIGHT;
    var PREC_CUT = PREC_IN + LOWEST_PREC * 3;

    signal input inp[CHANNELS][WIDTH][HEIGHT];
    signal output out[CHANNELS][WIDTH][HEIGHT];

    var invWH = getInverseFloat(WH, LOWEST_PREC);
    component mlp1 = DenseWithBN(CHANNELS, HIDDEN_SIZE, W1, b1, multiplier1, adder1);
    
    for (var r = 0; r < CHANNELS; r++) {
        var z = 0;
        for (var i = 0; i < WIDTH; i++) {
            for (var j = 0; j < HEIGHT; j++) {
                z += invWH * inp[r][i][j];
            }
        }
        mlp1.inp[r] <== z;
    }

    component activation;
    //use SHIFT = 254 for ReLU
    activation = VectorLeakyReLUwithCutPrecision(HIDDEN_SIZE, LOWEST_PREC, PREC_CUT, SHIFT);
    activation.inp <== mlp1.out;

    component mlp2 = DenseWithBN(HIDDEN_SIZE, CHANNELS, W2, b2, multiplier2, adder2);
    mlp2.inp <== activation.out;

    for (var r = 0; r < CHANNELS; r++) {
        for (var i = 0; i < WIDTH; i++) {
            for (var j = 0; j < HEIGHT; j++) {
                out[r][i][j] <== inp[r][i][j] * mlp2.out[r];
            }
        }
    }
}

template LookupSqueezeAndExcitation(WIDTH, HEIGHT, CHANNELS, HIDDEN_SIZE, LOWEST_CHUNK, CHUNK_IN, CHUNK_SIZE, W1, W2, b1, b2, multiplier1, adder1, multiplier2, adder2) {
    var WH = WIDTH * HEIGHT;
    var CHUNK_CUT = CHUNK_IN + LOWEST_CHUNK * 3;

    signal input inp[CHANNELS][WIDTH][HEIGHT];
    signal output out[CHANNELS][WIDTH][HEIGHT];

    var invWH = getInverseFloat(WH, LOWEST_CHUNK * CHUNK_SIZE);
    component mlp1 = DenseWithBN(CHANNELS, HIDDEN_SIZE, W1, b1, multiplier1, adder1);
    
    for (var r = 0; r < CHANNELS; r++) {
        var z = 0;
        for (var i = 0; i < WIDTH; i++) {
            for (var j = 0; j < HEIGHT; j++) {
                z += invWH * inp[r][i][j];
            }
        }
        mlp1.inp[r] <== z;
    }

    component activation;
    activation = VectorLookupReLU(HIDDEN_SIZE, LOWEST_CHUNK, CHUNK_CUT, CHUNK_SIZE);
    activation.inp <== mlp1.out;

    component mlp2 = DenseWithBN(HIDDEN_SIZE, CHANNELS, W2, b2, multiplier2, adder2);
    mlp2.inp <== activation.out;

    for (var r = 0; r < CHANNELS; r++) {
        for (var i = 0; i < WIDTH; i++) {
            for (var j = 0; j < HEIGHT; j++) {
                out[r][i][j] <== inp[r][i][j] * mlp2.out[r];
            }
        }
    }
}

template SEHeavyBlock(LENGTH, CHANNELS, HIDDEN_SIZE, FILTER, LOWEST_PREC, PREC_IN, SHIFT, W1, W2, b1, b2, multiplier1, adder1, multiplier2, adder2) {
    var FILTER_NUM = LENGTH \ FILTER;
    signal input inp[CHANNELS][LENGTH][LENGTH];
    signal output out[CHANNELS][LENGTH][LENGTH];
    assert(LENGTH % FILTER == 0);
    component seblocklight[FILTER_NUM][FILTER_NUM];

    for (var r1 = 0; r1 < FILTER_NUM; r1++) {
        for (var r2 = 0; r2 < FILTER_NUM; r2++) {
            seblocklight[r1][r2] = SqueezeAndExcitation(FILTER, FILTER, CHANNELS, HIDDEN_SIZE, LOWEST_PREC, PREC_IN, SHIFT, W1[r1][r2], W2[r1][r2], b1[r1][r2], b2[r1][r2], multiplier1[r1][r2], adder1[r1][r2], multiplier2[r1][r2], adder2[r1][r2]);

            for (var r = 0; r < CHANNELS; r++) {
                for (var i = 0; i < FILTER; i++) {
                    for (var j = 0; j < FILTER; j++) {
                        seblocklight[r1][r2].inp[r][i][j] <== inp[r][i + r1 * FILTER][j + r2 * FILTER];
                    }
                }
            }
            for (var r = 0; r < CHANNELS; r++) {
                for (var i = 0; i < FILTER; i++) {
                    for (var j = 0; j < FILTER; j++) {
                        out[r][i + r1 * FILTER][j + r2 * FILTER] <== seblocklight[r1][r2].out[r][i][j];
                    }
                }
            }
        }
    }
}

template SqueezeAndExcitation_ReLU6(WIDTH, HEIGHT, CHANNELS, HIDDEN_SIZE, LOWEST_PREC, PREC_IN, W1, W2, b1, b2, multiplier1, adder1, multiplier2, adder2) {
    var WH = WIDTH * HEIGHT;
    var PREC_CUT = PREC_IN + LOWEST_PREC * 3;

    signal input inp[CHANNELS][WIDTH][HEIGHT];
    signal output out[CHANNELS][WIDTH][HEIGHT];

    var invWH = getInverseFloat(WH, LOWEST_PREC);
    component mlp1 = DenseWithBN(CHANNELS, HIDDEN_SIZE, W1, b1, multiplier1, adder1);
    
    for (var r = 0; r < CHANNELS; r++) {
        var z = 0;
        for (var i = 0; i < WIDTH; i++) {
            for (var j = 0; j < HEIGHT; j++) {
                z += invWH * inp[r][i][j];
            }
        }
        mlp1.inp[r] <== z;
    }

    component activation;
    activation = VectorReLU6withCutPrecision(HIDDEN_SIZE, LOWEST_PREC, PREC_CUT);
    activation.inp <== mlp1.out;

    component mlp2 = DenseWithBN(HIDDEN_SIZE, CHANNELS, W2, b2, multiplier2, adder2);
    mlp2.inp <== activation.out;

    for (var r = 0; r < CHANNELS; r++) {
        for (var i = 0; i < WIDTH; i++) {
            for (var j = 0; j < HEIGHT; j++) {
                out[r][i][j] <== inp[r][i][j] * mlp2.out[r];
            }
        }
    }
}

template SEHeavyBlock_ReLU6(LENGTH, CHANNELS, HIDDEN_SIZE, FILTER, LOWEST_PREC, PREC_IN, W1, W2, b1, b2, multiplier1, adder1, multiplier2, adder2) {
    var FILTER_NUM = LENGTH \ FILTER;
    signal input inp[CHANNELS][LENGTH][LENGTH];
    signal output out[CHANNELS][LENGTH][LENGTH];
    assert(LENGTH % FILTER == 0);
    component seblocklight[FILTER_NUM][FILTER_NUM];

    for (var r1 = 0; r1 < FILTER_NUM; r1++) {
        for (var r2 = 0; r2 < FILTER_NUM; r2++) {
            seblocklight[r1][r2] = SqueezeAndExcitation_ReLU6(FILTER, FILTER, CHANNELS, HIDDEN_SIZE, LOWEST_PREC, PREC_IN, W1[r1][r2], W2[r1][r2], b1[r1][r2], b2[r1][r2], multiplier1[r1][r2], adder1[r1][r2], multiplier2[r1][r2], adder2[r1][r2]);

            for (var r = 0; r < CHANNELS; r++) {
                for (var i = 0; i < FILTER; i++) {
                    for (var j = 0; j < FILTER; j++) {
                        seblocklight[r1][r2].inp[r][i][j] <== inp[r][i + r1 * FILTER][j + r2 * FILTER];
                    }
                }
            }
            for (var r = 0; r < CHANNELS; r++) {
                for (var i = 0; i < FILTER; i++) {
                    for (var j = 0; j < FILTER; j++) {
                        out[r][i + r1 * FILTER][j + r2 * FILTER] <== seblocklight[r1][r2].out[r][i][j];
                    }
                }
            }
        }
    }
}

template SqueezeAndExcitation_HardSigmoid(WIDTH, HEIGHT, CHANNELS, HIDDEN_SIZE, LOWEST_PREC, PREC_IN, W1, W2, b1, b2, multiplier1, adder1, multiplier2, adder2) {
    var WH = WIDTH * HEIGHT;
    var PREC_CUT = PREC_IN + LOWEST_PREC * 3;

    signal input inp[CHANNELS][WIDTH][HEIGHT];
    signal output out[CHANNELS][WIDTH][HEIGHT];

    var invWH = getInverseFloat(WH, LOWEST_PREC);
    component mlp1 = DenseWithBN(CHANNELS, HIDDEN_SIZE, W1, b1, multiplier1, adder1);
    
    for (var r = 0; r < CHANNELS; r++) {
        var z = 0;
        for (var i = 0; i < WIDTH; i++) {
            for (var j = 0; j < HEIGHT; j++) {
                z += invWH * inp[r][i][j];
            }
        }
        mlp1.inp[r] <== z;
    }

    component activation;
    activation = VectorHardSigmoidwithCutPrecision(HIDDEN_SIZE, LOWEST_PREC, PREC_CUT);
    activation.inp <== mlp1.out;

    component mlp2 = DenseWithBN(HIDDEN_SIZE, CHANNELS, W2, b2, multiplier2, adder2);
    mlp2.inp <== activation.out;

    for (var r = 0; r < CHANNELS; r++) {
        for (var i = 0; i < WIDTH; i++) {
            for (var j = 0; j < HEIGHT; j++) {
                out[r][i][j] <== inp[r][i][j] * mlp2.out[r];
            }
        }
    }
}

template SEHeavyBlock_HardSigmoid(LENGTH, CHANNELS, HIDDEN_SIZE, FILTER, LOWEST_PREC, PREC_IN, W1, W2, b1, b2, multiplier1, adder1, multiplier2, adder2) {
    var FILTER_NUM = LENGTH \ FILTER;
    signal input inp[CHANNELS][LENGTH][LENGTH];
    signal output out[CHANNELS][LENGTH][LENGTH];
    assert(LENGTH % FILTER == 0);
    component seblocklight[FILTER_NUM][FILTER_NUM];

    for (var r1 = 0; r1 < FILTER_NUM; r1++) {
        for (var r2 = 0; r2 < FILTER_NUM; r2++) {
            seblocklight[r1][r2] = SqueezeAndExcitation_HardSigmoid(FILTER, FILTER, CHANNELS, HIDDEN_SIZE, LOWEST_PREC, PREC_IN, W1[r1][r2], W2[r1][r2], b1[r1][r2], b2[r1][r2], multiplier1[r1][r2], adder1[r1][r2], multiplier2[r1][r2], adder2[r1][r2]);

            for (var r = 0; r < CHANNELS; r++) {
                for (var i = 0; i < FILTER; i++) {
                    for (var j = 0; j < FILTER; j++) {
                        seblocklight[r1][r2].inp[r][i][j] <== inp[r][i + r1 * FILTER][j + r2 * FILTER];
                    }
                }
            }
            for (var r = 0; r < CHANNELS; r++) {
                for (var i = 0; i < FILTER; i++) {
                    for (var j = 0; j < FILTER; j++) {
                        out[r][i + r1 * FILTER][j + r2 * FILTER] <== seblocklight[r1][r2].out[r][i][j];
                    }
                }
            }
        }
    }
}

template SqueezeAndExcitation_HardSwish(WIDTH, HEIGHT, CHANNELS, HIDDEN_SIZE, LOWEST_PREC, PREC_IN, W1, W2, b1, b2, multiplier1, adder1, multiplier2, adder2) {
    var WH = WIDTH * HEIGHT;
    var PREC_CUT = PREC_IN + LOWEST_PREC * 3;

    signal input inp[CHANNELS][WIDTH][HEIGHT];
    signal output out[CHANNELS][WIDTH][HEIGHT];

    var invWH = getInverseFloat(WH, LOWEST_PREC);
    component mlp1 = DenseWithBN(CHANNELS, HIDDEN_SIZE, W1, b1, multiplier1, adder1);
    
    for (var r = 0; r < CHANNELS; r++) {
        var z = 0;
        for (var i = 0; i < WIDTH; i++) {
            for (var j = 0; j < HEIGHT; j++) {
                z += invWH * inp[r][i][j];
            }
        }
        mlp1.inp[r] <== z;
    }

    component activation;
    activation = VectorHardSwishwithCutPrecision(HIDDEN_SIZE, LOWEST_PREC, PREC_CUT);
    activation.inp <== mlp1.out;

    component mlp2 = DenseWithBN(HIDDEN_SIZE, CHANNELS, W2, b2, multiplier2, adder2);
    mlp2.inp <== activation.out;

    for (var r = 0; r < CHANNELS; r++) {
        for (var i = 0; i < WIDTH; i++) {
            for (var j = 0; j < HEIGHT; j++) {
                out[r][i][j] <== inp[r][i][j] * mlp2.out[r];
            }
        }
    }
}

template SEHeavyBlock_HardSwish(LENGTH, CHANNELS, HIDDEN_SIZE, FILTER, LOWEST_PREC, PREC_IN, W1, W2, b1, b2, multiplier1, adder1, multiplier2, adder2) {
    var FILTER_NUM = LENGTH \ FILTER;
    signal input inp[CHANNELS][LENGTH][LENGTH];
    signal output out[CHANNELS][LENGTH][LENGTH];
    assert(LENGTH % FILTER == 0);
    component seblocklight[FILTER_NUM][FILTER_NUM];

    for (var r1 = 0; r1 < FILTER_NUM; r1++) {
        for (var r2 = 0; r2 < FILTER_NUM; r2++) {
            seblocklight[r1][r2] = SqueezeAndExcitation_HardSwish(FILTER, FILTER, CHANNELS, HIDDEN_SIZE, LOWEST_PREC, PREC_IN, W1[r1][r2], W2[r1][r2], b1[r1][r2], b2[r1][r2], multiplier1[r1][r2], adder1[r1][r2], multiplier2[r1][r2], adder2[r1][r2]);

            for (var r = 0; r < CHANNELS; r++) {
                for (var i = 0; i < FILTER; i++) {
                    for (var j = 0; j < FILTER; j++) {
                        seblocklight[r1][r2].inp[r][i][j] <== inp[r][i + r1 * FILTER][j + r2 * FILTER];
                    }
                }
            }
            for (var r = 0; r < CHANNELS; r++) {
                for (var i = 0; i < FILTER; i++) {
                    for (var j = 0; j < FILTER; j++) {
                        out[r][i + r1 * FILTER][j + r2 * FILTER] <== seblocklight[r1][r2].out[r][i][j];
                    }
                }
            }
        }
    }
}

template LookupSEHeavyBlock(LENGTH, CHANNELS, HIDDEN_SIZE, FILTER, LOWEST_CHUNK, CHUNK_IN, CHUNK_SIZE, W1, W2, b1, b2, multiplier1, adder1, multiplier2, adder2) {
    var FILTER_NUM = LENGTH \ FILTER;
    signal input inp[CHANNELS][LENGTH][LENGTH];
    signal output out[CHANNELS][LENGTH][LENGTH];

    assert(LENGTH % FILTER == 0);
    component seblocklight[FILTER_NUM][FILTER_NUM];

    for (var r1 = 0; r1 < FILTER_NUM; r1++) {
        for (var r2 = 0; r2 < FILTER_NUM; r2++) {
            seblocklight[r1][r2] = LookupSqueezeAndExcitation(FILTER, FILTER, CHANNELS, HIDDEN_SIZE, LOWEST_CHUNK, CHUNK_IN, CHUNK_SIZE, W1[r1][r2], W2[r1][r2], b1[r1][r2], b2[r1][r2], multiplier1[r1][r2], adder1[r1][r2], multiplier2[r1][r2], adder2[r1][r2]);

            for (var r = 0; r < CHANNELS; r++) {
                for (var i = 0; i < FILTER; i++) {
                    for (var j = 0; j < FILTER; j++) {
                        seblocklight[r1][r2].inp[r][i][j] <== inp[r][i + r1 * FILTER][j + r2 * FILTER];
                    }
                }
            }

            for (var r = 0; r < CHANNELS; r++) {
                for (var i = 0; i < FILTER; i++) {
                    for (var j = 0; j < FILTER; j++) {
                        out[r][i + r1 * FILTER][j + r2 * FILTER] <== seblocklight[r1][r2].out[r][i][j];
                    }
                }
            }
        }
    }
}
