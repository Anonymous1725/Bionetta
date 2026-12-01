pragma circom 2.1.6;

template ReLU6withCutPrecision(PREC_NEW, PREC_OLD) {
    assert (PREC_NEW <= PREC_OLD);
    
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
    pow = 1;
    for (var i = 0; i < 253; i++) {
        if (i <= 252 - (PREC_OLD-PREC_NEW)) {
            bits2Num += pow * absInBits[(PREC_OLD-PREC_NEW) + i];
        }
        pow += pow;
    }

    var sum_high_bits = 0;
    for (var i = PREC_OLD + 3; i < 253; i++) {
        sum_high_bits += absInBits[i];
    }

    var sum_low_bits = 0;
    for (var i = 0; i < PREC_OLD + 1; i++) {
        sum_low_bits += absInBits[i];
    }

    signal invHighBits <-- sum_high_bits != 0 ? 1 / sum_high_bits : 0;
    signal highBits <==  -sum_high_bits * invHighBits + 1;
    (sum_high_bits) * highBits === 0;

    signal temp <== absInBits[PREC_OLD + 1] * absInBits[PREC_OLD + 2];
    signal temp2 <== temp * sum_low_bits;

    signal invLowBits <-- temp2 != 0 ? 1 / temp2 : 0;
    signal lowBits <==  -temp2 * invLowBits + 1;
    (temp2) * lowBits === 0;
    
    signal sign6 <== lowBits * highBits;

    var bits6 = 6 << PREC_NEW;

    signal out6 <== (bits2Num - bits6) * sign6 + bits6;
    out <== out6 * sign;
}

template VectorReLU6withCutPrecision(LENGTH, PREC_NEW, PREC_OLD) {
    assert (PREC_NEW <= PREC_OLD);

    signal input inp[LENGTH];
    signal output out[LENGTH];

    component activation[LENGTH];

    for (var i = 0; i < LENGTH; i++) {
        activation[i] = ReLU6withCutPrecision(PREC_NEW, PREC_OLD);
        activation[i].inp <== inp[i];
        out[i] <== activation[i].out;
    }
}

template TensorReLU6withCutPrecision(WIDTH, HEIGHT, CHANNELS, PREC_NEW, PREC_OLD) {
    assert (PREC_NEW <= PREC_OLD);

    signal input inp[CHANNELS][HEIGHT][WIDTH];
    signal output out[CHANNELS][HEIGHT][WIDTH];

    component activation[CHANNELS][HEIGHT][WIDTH];

    for (var i = 0; i < CHANNELS; i++) {
        for (var j = 0; j < HEIGHT; j++) {
            for (var k = 0; k < WIDTH; k++) {
                activation[i][j][k] = ReLU6withCutPrecision(PREC_NEW, PREC_OLD);
                activation[i][j][k].inp <== inp[i][j][k];
                out[i][j][k] <== activation[i][j][k].out;
            }
        }
    }
}