pragma circom 2.1.6;

include "../activation/includes.circom";
include "../tools.circom";
include "../../float/float.circom";

//Dense - calculates in*W^T + b, for weights W and bias b. Dense is similar to pytorch implementation
template Dense(sizeIn, sizeOut, W, b) {
    signal input inp[sizeIn];
    signal output out[sizeOut];

    for (var j = 0; j < sizeOut; j++) {
        var sum = 0;
        for (var i = 0; i < sizeIn; i++) {
            sum += inp[i] * W[j][i];
        }
        out[j] <== sum + b[j];
    }
}

// k layers, each presented as matrix n*m
template SumPooling2D(k, n, m) {
    signal input inp[k][n][m];
    signal output out[k][n \ 2][m \ 2];

    for (var r = 0; r < k; r++) {
        for (var i = 0; i < n\2; i++) {
            for (var j = 0; j < m\2; j++) {
                out[r][i][j] <== inp[r][2*i][2*j] + 
                                 inp[r][2*i+1][2*j] + 
                                 inp[r][2*i][2*j+1] + 
                                 inp[r][2*i+1][2*j+1];
            }
        }
    }
}

template AveragePooling2D(WIDTH, HEIGHT, CHANNELS, LOWEST_PREC) {
    signal input inp[CHANNELS][WIDTH][HEIGHT];
    signal output out[CHANNELS][WIDTH \ 2][HEIGHT \ 2];

    var inv4 = getInverseFloat(4, LOWEST_PREC);

    for (var r = 0; r < CHANNELS; r++) {
        for (var i = 0; i < WIDTH\2; i++) {
            for (var j = 0; j < HEIGHT\2; j++) {
                out[r][i][j] <== inv4 * (
                    inp[r][2*i][2*j] + 
                    inp[r][2*i+1][2*j] + 
                    inp[r][2*i][2*j+1] + 
                    inp[r][2*i+1][2*j+1]
                );
            }
        }
    }
}

template Flatten(WIDTH, HEIGHT, CHANNELS, SIZE_OUT, W, b) {
    var CWH = CHANNELS * WIDTH * HEIGHT;
    signal input inp[CHANNELS][WIDTH][HEIGHT];

    component mlp = Dense(CWH, SIZE_OUT, W, b);

    for (var i = 0; i < CHANNELS; i++) {
        for (var j = 0; j < HEIGHT; j++) {
            for (var k = 0; k < WIDTH; k++) {
                mlp.inp[i + j * CHANNELS * WIDTH + k * CHANNELS] <== inp[i][j][k];
            }
        }
    }

    signal output out[SIZE_OUT];
    for (var i = 0; i < SIZE_OUT; i++) {
        out[i] <== mlp.out[i];
    }
}

template L2UnitNormalization(n, prec) {
    signal input inp[n];
    
    component sum = GetSumOfNElements(n);
    for(var i = 0; i < n; i++) {
        sum.inp[i] <== inp[i] * inp[i];
    }

    component sqrt = FloatSqrt(253, 62);
    sqrt.inp <== sum.out;

    component inv = FloatInverse(253, 62, prec);
    inv.inp <== sqrt.out;

    signal output out[n];

    for (var i = 0; i < n; i++) {
        out[i] <== inp[i] * inv.out;
    }
}

template GlobalAveragePooling2D(LENGTH, CHANNELS, LOWEST_PREC) {
    signal input inp[CHANNELS][LENGTH][LENGTH];
    signal output out[CHANNELS];

    signal inv <== getInverseFloat(LENGTH*LENGTH, LOWEST_PREC);

    component sums[CHANNELS];
    for (var r = 0; r < CHANNELS; r++) {
        sums[r] = GetSumOfNElements(LENGTH*LENGTH);
        for (var i = 0; i < LENGTH; i++) {
            for (var j = 0; j < LENGTH; j++) {
                sums[r].inp[j + i*LENGTH] <== inp[r][i][j];
            }
        }
        out[r] <== sums[r].out * inv;
    }
}

template PrecisionIncr(LENGTH, CHANNELS, PREC_INCR) {
    signal input inp[CHANNELS][LENGTH][LENGTH];
    signal output out[CHANNELS][LENGTH][LENGTH];

    var incr = (1 << PREC_INCR);

    for (var i = 0; i < CHANNELS; i++) {
        for (var j = 0; j < LENGTH; j++) {
            for (var k = 0; k < LENGTH; k++) {
                out[i][j][k] <== inp[i][j][k] * incr;
            }
        }
    }
}

template TensorAdd(WIDTH, HEIGHT, CHANNELS) {
    signal input in1[CHANNELS][WIDTH][HEIGHT];
    signal input in2[CHANNELS][WIDTH][HEIGHT];

    signal output out[CHANNELS][WIDTH][HEIGHT];

    for (var i = 0; i < CHANNELS; i++) {
        for (var j = 0; j < WIDTH; j++) {
            for (var k = 0; k < HEIGHT; k++) {
                out[i][j][k] <== in1[i][j][k] + in2[i][j][k];
            }
        }
    }
}