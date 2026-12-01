pragma circom 2.1.6;

include "./simple_layers.circom";
include "./padding.circom";

function max(a, b) {
    if (a > b) {
        return a;
    }
    else {
        return b;
    }
}

function padding_along(len_in, filter, stride) {
    if (len_in % stride == 0) {
        return max(filter - stride, 0);
    }
    else {
        return max(filter - (len_in % stride), 0);
    }
}

template Conv2D(LENGTH_IN, CHANNELS_IN, LENGTH_OUT, CHANNELS_OUT, FILTER, STRIDE, weights) {
    var PADDING_ALONG = padding_along(LENGTH_IN, FILTER, STRIDE);
    var PADDING_LEFT = PADDING_ALONG \ 2;
    var PADDING_RIGHT = PADDING_ALONG - PADDING_LEFT;
    var FILTER_ELEMENTS = FILTER * FILTER * CHANNELS_IN;

    signal input inp[CHANNELS_IN][LENGTH_IN][LENGTH_IN];

    signal output out[CHANNELS_OUT][LENGTH_OUT][LENGTH_OUT];

    component padded_inp = AddPadding(LENGTH_IN, LENGTH_IN, CHANNELS_IN, PADDING_LEFT, PADDING_LEFT, PADDING_RIGHT, PADDING_RIGHT);
    padded_inp.inp <== inp;

    for (var r1 = 0; r1 < CHANNELS_OUT; r1++) {
        for (var r2 = 0; r2 < LENGTH_OUT; r2++) {
            for (var r3 = 0; r3 < LENGTH_OUT; r3++) {
                var sum = 0;
                for (var i = 0; i < CHANNELS_IN; i++) {
                    for (var j = 0; j < FILTER; j++) {
                        for (var k = 0; k < FILTER; k++) {
                            sum += weights[j][k][i][r1] * padded_inp.out[i][j + r2 * STRIDE][k + r3 * STRIDE];
                        }
                    }
                }
                out[r1][r2][r3] <== sum;
            }
        }        
    }
}

template DepthwiseConv2D(LENGTH_IN, CHANNELS_IN, LENGTH_OUT, DEPTH_MULTIPLIER, FILTER, STRIDE, weights) {
    var PADDING_ALONG = padding_along(LENGTH_IN, FILTER, STRIDE);
    var PADDING_LEFT = PADDING_ALONG \ 2;
    var PADDING_RIGHT = PADDING_ALONG - PADDING_LEFT;
    var FILTER_ELEMENTS = FILTER * FILTER;
    var CHANNELS_OUT = CHANNELS_IN * DEPTH_MULTIPLIER;

    signal input inp[CHANNELS_IN][LENGTH_IN][LENGTH_IN];
    signal output out[CHANNELS_OUT][LENGTH_OUT][LENGTH_OUT];

    component padded_inp = AddPadding(LENGTH_IN, LENGTH_IN, CHANNELS_IN, PADDING_LEFT, PADDING_LEFT, PADDING_RIGHT, PADDING_RIGHT);
    padded_inp.inp <== inp;

    for (var r1 = 0; r1 < CHANNELS_OUT; r1++) {
        for (var r2 = 0; r2 < LENGTH_OUT; r2++) {
            for (var r3 = 0; r3 < LENGTH_OUT; r3++) {
                var sum = 0;

                var input_channel = r1 \ DEPTH_MULTIPLIER;
                var depth_idx = r1 % DEPTH_MULTIPLIER;

                for (var j = 0; j < FILTER; j++) {
                    for (var k = 0; k < FILTER; k++) {
                        sum += weights[j][k][input_channel][depth_idx] * padded_inp.out[input_channel][j + r2 * STRIDE][k + r3 * STRIDE];
                    }
                }

                out[r1][r2][r3] <== sum;
            }
        }        
    }
}

template Conv2DSBias(LENGTH_IN, CHANNELS_IN, LENGTH_OUT, CHANNELS_OUT, FILTER, STRIDE, weights, bias) {
    var PADDING_ALONG = padding_along(LENGTH_IN, FILTER, STRIDE);
    var PADDING_LEFT = PADDING_ALONG \ 2;
    var PADDING_RIGHT = PADDING_ALONG - PADDING_LEFT;
    var FILTER_ELEMENTS = FILTER * FILTER * CHANNELS_IN;

    signal input inp[CHANNELS_IN][LENGTH_IN][LENGTH_IN];

    signal output out[CHANNELS_OUT][LENGTH_OUT][LENGTH_OUT];

    component padded_inp = AddPadding(LENGTH_IN, LENGTH_IN, CHANNELS_IN, PADDING_LEFT, PADDING_LEFT, PADDING_RIGHT, PADDING_RIGHT);
    padded_inp.inp <== inp;

    for (var r1 = 0; r1 < CHANNELS_OUT; r1++) {
        for (var r2 = 0; r2 < LENGTH_OUT; r2++) {
            for (var r3 = 0; r3 < LENGTH_OUT; r3++) {
                var sum = 0;
                for (var i = 0; i < CHANNELS_IN; i++) {
                    for (var j = 0; j < FILTER; j++) {
                        for (var k = 0; k < FILTER; k++) {
                            sum += weights[j][k][i][r1] * padded_inp.out[i][j + r2 * STRIDE][k + r3 * STRIDE];
                        }
                    }
                }
                out[r1][r2][r3] <== sum + bias[r1];
            }
        }        
    }
}

template DepthwiseConv2DBias(LENGTH_IN, CHANNELS_IN, LENGTH_OUT, DEPTH_MULTIPLIER, FILTER, STRIDE, weights, bias) {
    var PADDING_ALONG = padding_along(LENGTH_IN, FILTER, STRIDE);
    var PADDING_LEFT = PADDING_ALONG \ 2;
    var PADDING_RIGHT = PADDING_ALONG - PADDING_LEFT;
    var FILTER_ELEMENTS = FILTER * FILTER;
    var CHANNELS_OUT = CHANNELS_IN * DEPTH_MULTIPLIER;

    signal input inp[CHANNELS_IN][LENGTH_IN][LENGTH_IN];
    signal output out[CHANNELS_OUT][LENGTH_OUT][LENGTH_OUT];

    component padded_inp = AddPadding(LENGTH_IN, LENGTH_IN, CHANNELS_IN, PADDING_LEFT, PADDING_LEFT, PADDING_RIGHT, PADDING_RIGHT);
    padded_inp.inp <== inp;

    for (var r1 = 0; r1 < CHANNELS_OUT; r1++) {
        for (var r2 = 0; r2 < LENGTH_OUT; r2++) {
            for (var r3 = 0; r3 < LENGTH_OUT; r3++) {
                var sum = 0;

                var input_channel = r1 \ DEPTH_MULTIPLIER;
                var depth_idx = r1 % DEPTH_MULTIPLIER;

                for (var j = 0; j < FILTER; j++) {
                    for (var k = 0; k < FILTER; k++) {
                        sum += weights[j][k][input_channel][depth_idx] * padded_inp.out[input_channel][j + r2 * STRIDE][k + r3 * STRIDE];
                    }
                }

                out[r1][r2][r3] <== sum + bias[r1];
            }
        }        
    }
}