pragma circom 2.1.6;

include "./padding.circom";
include "../../float/float.circom";

template FloatMax() {
    signal input inp1;
    signal input inp2;

    signal output out;


    var absBits[253] = abs_in_bits(inp1 - inp2);

    signal absInBits[253];
    var abs = 0;
    var pow = 1;
    for (var i = 0; i < 253; i++) {
        absInBits[i] <-- absBits[i];
        absInBits[i]*(1-absInBits[i]) === 0;
        abs += pow * absInBits[i];
        pow += pow;
    }
    (abs - (inp1 - inp2))*(abs + (inp1 - inp2)) === 0;
    
    signal inv <-- ((inp1 - inp2) - abs) != 0 ? 1 / ((inp1 - inp2) - abs) : 0;
    
    signal sign <==  -((inp1 - inp2) - abs) * inv + 1;
    ((inp1 - inp2) - abs) * sign === 0;

    out <== sign * (inp1 - inp2) + inp2;
}

template VectorFloatMax(LENGTH) {

    signal input inp[LENGTH];

    component maximums[LENGTH - 1]; 

    maximums[0] = FloatMax();
    maximums[0].inp1 <== inp[0];
    maximums[0].inp2 <== inp[1];

    for (var i = 1; i < LENGTH - 1; i++) {
        maximums[i] = FloatMax();
        maximums[i].inp1 <== maximums[i - 1].out;
        maximums[i].inp2 <== inp[i+1];
    }

    signal output out <== maximums[LENGTH - 2].out;
}

template MaxPooling2D(LENGTH_IN, CHANNELS, LENGTH_OUT, FILTER) {
    var STRIDE = LENGTH_IN \ LENGTH_OUT;
    var PADDING_BEF = (FILTER - STRIDE) \ 2;
    var PADDING_AFT = PADDING_BEF + (FILTER - STRIDE) % 2;
    var FILTER_ELEMENTS = FILTER * FILTER;

    signal input inp[CHANNELS][LENGTH_IN][LENGTH_IN];

    signal output out[CHANNELS][LENGTH_OUT][LENGTH_OUT];

    component padded_inp = AddPadding(LENGTH_IN, LENGTH_IN, CHANNELS, PADDING_BEF, PADDING_BEF, PADDING_AFT, PADDING_AFT);
    padded_inp.inp <== inp;

    component maximums[CHANNELS][LENGTH_OUT][LENGTH_OUT];

    for (var r1 = 0; r1 < CHANNELS; r1++) {
        for (var r2 = 0; r2 < LENGTH_OUT; r2++) {
            for (var r3 = 0; r3 < LENGTH_OUT; r3++) {
                
                maximums[r1][r2][r3] = VectorFloatMax(FILTER * FILTER);
                
                for (var j = 0; j < FILTER; j++) {
                    for (var k = 0; k < FILTER; k++) {
                        maximums[r1][r2][r3].inp[k + FILTER*j] <== padded_inp.out[r1][j + r2 * STRIDE][k + r3 * STRIDE];
                    }
                }

                out[r1][r2][r3] <== maximums[r1][r2][r3].out;
            }
        }        
    }
}