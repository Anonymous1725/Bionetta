pragma circom 2.1.6;

template HardSigmoidwithCutPrecision(PREC_NEW, PREC_OLD) {
    assert (PREC_NEW <= PREC_OLD);
    
    signal input inp;
    signal output out;

    var bitsSixth = inv(6 << PREC_NEW, PREC_NEW);

    var PREC_INCR = PREC_OLD + PREC_NEW;

    var bits3old = 3<<PREC_OLD;

    var absBits[253] = abs_in_bits((inp + bits3old) * bitsSixth);

    signal absInBits[253];
    var abs = 0;
    var pow = 1;
    for (var i = 0; i < 253; i++) {
        absInBits[i] <-- absBits[i];
        absInBits[i]*(1-absInBits[i]) === 0;
        abs += pow * absInBits[i];
        pow += pow;
    }
    (abs - (inp + bits3old) * bitsSixth)*(abs + (inp + bits3old) * bitsSixth) === 0;
    
    signal inv <-- ((inp + bits3old) * bitsSixth - abs) != 0 ? 1 / ((inp + bits3old) * bitsSixth - abs) : 0;
    
    signal sign <==  -((inp + bits3old) * bitsSixth - abs) * inv + 1;
    ((inp + bits3old) * bitsSixth - abs) * sign === 0;

    var bits2Num = 0;
    pow = 1;
    for (var i = 0; i < 253; i++) {
        if (i <= 252 - (PREC_INCR-PREC_NEW)) {
            bits2Num += pow * absInBits[(PREC_INCR-PREC_NEW) + i];
        }
        pow += pow;
    }

    var sum_high_bits = 0;
    for (var i = PREC_INCR; i < 253; i++) {
        sum_high_bits += absInBits[i];
    }

    var sum_low_bits = 0;
    for (var i = 0; i < PREC_INCR - 1; i++) {
        sum_low_bits += absInBits[i];
    }

    signal invHighBits <-- sum_high_bits != 0 ? 1 / sum_high_bits : 0;
    signal highBits <==  -sum_high_bits * invHighBits + 1;

    signal temp <== absInBits[PREC_INCR] * sum_low_bits;

    signal invLowBits <-- temp != 0 ? 1 / temp : 0;
    signal lowBits <==  -temp * invLowBits + 1;
    
    signal sign1 <== lowBits * highBits;

    var bits1 = 1 << PREC_NEW;

    signal out1 <== (bits2Num - bits1) * sign1 + bits1;
    out <== out1 * sign;
}

template VectorHardSigmoidwithCutPrecision(LENGTH, PREC_NEW, PREC_OLD) {
    assert (PREC_NEW <= PREC_OLD);

    signal input inp[LENGTH];
    signal output out[LENGTH];

    component activation[LENGTH];

    for (var i = 0; i < LENGTH; i++) {
        activation[i] = HardSigmoidwithCutPrecision(PREC_NEW, PREC_OLD);
        activation[i].inp <== inp[i];
        out[i] <== activation[i].out;
    }
}

template TensorHardSigmoidwithCutPrecision(WIDTH, HEIGHT, CHANNELS, PREC_NEW, PREC_OLD) {
    assert (PREC_NEW <= PREC_OLD);

    signal input inp[CHANNELS][HEIGHT][WIDTH];
    signal output out[CHANNELS][HEIGHT][WIDTH];

    component activation[CHANNELS][HEIGHT][WIDTH];

    for (var i = 0; i < CHANNELS; i++) {
        for (var j = 0; j < HEIGHT; j++) {
            for (var k = 0; k < WIDTH; k++) {
                activation[i][j][k] = HardSigmoidwithCutPrecision(PREC_NEW, PREC_OLD);
                activation[i][j][k].inp <== inp[i][j][k];
                out[i][j][k] <== activation[i][j][k].out;
            }
        }
    }
}