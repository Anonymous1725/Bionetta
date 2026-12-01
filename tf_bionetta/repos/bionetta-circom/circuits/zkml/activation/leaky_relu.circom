pragma circom 2.1.6;

template LeakyReLUwithCutPrecision(PREC_NEW, PREC_OLD, SHIFT) {
    assert (PREC_NEW <= PREC_OLD);

    //Decided to use constant value, change if needed, if a is power of 2 allows to save constraints by half

    signal input inp;
    signal output out;

    var absBits[253] = abs_in_bits(inp);

    signal absInBits[253];
    var abs = 0;
    var pow = 1;
    for (var i = 0; i < 253; i++) {
        absInBits[i] <-- absBits[i];
        absInBits[i]*(1-absInBits[i]) === 0;
        abs += pow * absInBits[i];
        pow += pow;
    }
    (abs - inp)*(abs + inp) === 0;
    
    signal inv <-- (inp - abs) != 0 ? 1 / (inp - abs) : 0;
    
    signal sign <==  -(inp - abs) * inv + 1;
    (inp - abs) * sign === 0;

    var bits2Num = 0;
    var bits2NumA = 0;
    pow = 1;
    for (var i = 0; i < 253; i++) {
        if (i <= 252 - (PREC_OLD-PREC_NEW)) {
            bits2Num += pow * absInBits[(PREC_OLD-PREC_NEW) + i];
        }
        if (i <= 252 - (PREC_OLD-PREC_NEW+SHIFT)) {
            bits2NumA += pow * absInBits[(PREC_OLD-PREC_NEW+SHIFT) + i];
        }
        pow += pow;
    }

    out <== (bits2Num + bits2NumA) * sign - bits2NumA;
    
}

template VectorLeakyReLUwithCutPrecision(LENGTH, PREC_NEW, PREC_OLD, SHIFT) {
    assert (PREC_NEW <= PREC_OLD);

    signal input inp[LENGTH];
    signal output out[LENGTH];

    component activation[LENGTH];

    for (var i = 0; i < LENGTH; i++) {
        activation[i] = LeakyReLUwithCutPrecision(PREC_NEW, PREC_OLD, SHIFT);
        activation[i].inp <== inp[i];
        out[i] <== activation[i].out;
    }
}

template TensorLeakyReLUwithCutPrecision(WIDTH, HEIGHT, CHANNELS, PREC_NEW, PREC_OLD, SHIFT) {
    assert (PREC_NEW <= PREC_OLD);

    signal input inp[CHANNELS][HEIGHT][WIDTH];
    signal output out[CHANNELS][HEIGHT][WIDTH];

    component activation[CHANNELS][HEIGHT][WIDTH];

    for (var i = 0; i < CHANNELS; i++) {
        for (var j = 0; j < HEIGHT; j++) {
            for (var k = 0; k < WIDTH; k++) {
                activation[i][j][k] = LeakyReLUwithCutPrecision(PREC_NEW, PREC_OLD, SHIFT);
                activation[i][j][k].inp <== inp[i][j][k];
                out[i][j][k] <== activation[i][j][k].out;
            }
        }
    }
}