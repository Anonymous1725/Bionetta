pragma circom 2.1.6;

include "./relu6.circom";
include "../../float/float.circom";

template HardSwishwithCutPrecision(PREC_NEW, PREC_OLD) {
    assert (PREC_NEW <= PREC_OLD);
    
    signal input inp;
    signal output out;
    
    component relu6 = ReLU6withCutPrecision(PREC_NEW, PREC_OLD);
    relu6.inp <== inp+(3<<PREC_OLD);

    var bitsSixth = inv(6 << PREC_NEW, PREC_NEW);
    signal mult <== bitsSixth * relu6.out * inp;

    component cut = CutPrecision(PREC_NEW, 2*PREC_NEW+PREC_OLD);
    cut.inp <== mult;

    out <== cut.out;
}

template VectorHardSwishwithCutPrecision(LENGTH, PREC_NEW, PREC_OLD) {
    assert (PREC_NEW <= PREC_OLD);

    signal input inp[LENGTH];
    signal output out[LENGTH];

    component activation[LENGTH];

    for (var i = 0; i < LENGTH; i++) {
        activation[i] = HardSwishwithCutPrecision(PREC_NEW, PREC_OLD);
        activation[i].inp <== inp[i];
        out[i] <== activation[i].out;
    }
}

template TensorHardSwishwithCutPrecision(WIDTH, HEIGHT, CHANNELS, PREC_NEW, PREC_OLD) {
    assert (PREC_NEW <= PREC_OLD);

    signal input inp[CHANNELS][HEIGHT][WIDTH];
    signal output out[CHANNELS][HEIGHT][WIDTH];

    component activation[CHANNELS][HEIGHT][WIDTH];

    for (var i = 0; i < CHANNELS; i++) {
        for (var j = 0; j < HEIGHT; j++) {
            for (var k = 0; k < WIDTH; k++) {
                activation[i][j][k] = HardSwishwithCutPrecision(PREC_NEW, PREC_OLD);
                activation[i][j][k].inp <== inp[i][j][k];
                out[i][j][k] <== activation[i][j][k].out;
            }
        }
    }
}