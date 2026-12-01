pragma circom 2.1.6;

include "./simple_layers.circom";

template BatchNormThroughChannels(LENGTH, CHANNELS, multiplier, adder) {
    signal input inp[CHANNELS][LENGTH][LENGTH];

    signal output out[CHANNELS][LENGTH][LENGTH];

    for (var i = 0; i < CHANNELS; i++) {
        for (var j = 0; j < LENGTH; j++) {
            for (var k = 0; k < LENGTH; k++) {
                out[i][j][k] <== inp[i][j][k] * multiplier[i] + adder[i];
            }
        }
    }
}

template BatchNormVec(SIZE, multiplier, adder) {
    signal input inp[SIZE];

    signal output out[SIZE];

    for (var i = 0; i < SIZE; i++) {
        out[i] <== inp[i] * multiplier[i] + adder[i];
    }
}

template BatchNormVecSame(SIZE, multiplier, adder) {
    signal input inp[SIZE];

    signal output out[SIZE];

    for (var i = 0; i < SIZE; i++) {
        out[i] <== inp[i] * multiplier + adder;
    }
}

template DenseWithBN(sizeIn, sizeOut, W, b, multiplier, adder) {
    signal input inp[sizeIn];
    signal output out[sizeOut];

    for (var j = 0; j < sizeOut; j++) {
        var sum = 0;
        for (var i = 0; i < sizeIn; i++) {
            sum += inp[i] * (multiplier[j] * W[j][i]);
        }
        out[j] <== sum + (b[j] * multiplier[j] + adder[j]);
    }
}