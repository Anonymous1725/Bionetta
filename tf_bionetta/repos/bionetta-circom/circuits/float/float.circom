pragma circom  2.1.6;

include "../int/arithmetic.circom";
include "./floatFunc.circom";
include "../utils/switcher.circom";
include "../bitify/comparators.circom";

// There are some templates to operate with float nums
// In our implementation, every float number has presicion n,
// which mean that our representation on number:
// our_representation = (real_number * 2 **n) % 1
// for example, 6.5 with presition 8 will be (6.5 * 2**8) // 1 = 1664
// Addition and substraction for those numbers is the same as default:
// c <== a + b,
// a, b, c - floats in our realisation
// (don`t forget about linear constraint here!)

template CutPrecision(PREC_NEW, PREC_OLD) {
    assert(PREC_NEW < PREC_OLD);

    signal input inp;
    signal output out;

    var absBits[253] = abs_in_bits(inp);

    signal absInBits[253];
    component abs = Bits2Num(253);
    for (var i = 0; i < 253; i++) {
        absInBits[i] <-- absBits[i];
        absInBits[i]*(1-absInBits[i]) === 0;
        abs.inp[i] <== absInBits[i];
    }
    (abs.out - inp)*(abs.out + inp) === 0;

    component sign = IsEqual();
    sign.inp[0] <== abs.out;
    sign.inp[1] <== inp;

    component bits2Num = Bits2Num(253);
    for (var i = 0; i < 253; i++) {
        if (i > 252 - (PREC_OLD-PREC_NEW)) {
            bits2Num.inp[i] <== 0;
        }
        else {
            bits2Num.inp[i] <== absInBits[(PREC_OLD-PREC_NEW) + i];
        }
    }
    component switcher = Switcher();
    switcher.cond <== 1 - sign.out;
    switcher.inp[0] <== bits2Num.out * sign.out;
    switcher.inp[1] <== -bits2Num.out * (1 - sign.out);
    out <== switcher.out[0];
}

template LookupCutPrecision(CHUNK_NEW, CHUNK_OLD, CHUNK_SIZE) {
    assert(CHUNK_NEW < CHUNK_OLD);

    signal input inp;
    signal output out;

    signal output l00k4p[253 \ CHUNK_SIZE];

    var absChunks[253 \ CHUNK_SIZE];

    var value = inp;
    if (0 - value > value) {
        value = -value;
    }
    for (var i = 0; i < 253 \ CHUNK_SIZE; i++) {
        absChunks[i] = (value >> (i * CHUNK_SIZE)) & ((1 << CHUNK_SIZE) - 1);
    }

    var abs = 0;
    var pow = 1;
    for (var i = 0; i < 253 \ CHUNK_SIZE; i++) {
        l00k4p[i] <-- absChunks[i];
        abs += pow * l00k4p[i];
        pow *= 1<<CHUNK_SIZE;
    }
    (abs - inp)*(abs + inp) === 0;
    
    signal inv <-- (inp - abs) != 0 ? 1 / (inp - abs) : 0;
    
    signal sign <==  -(inp - abs) * inv + 1;
    (inp - abs) * sign === 0;

    var chunk2Num = 0;
    pow = 1;
    for (var i = 0; i < 253 \ CHUNK_SIZE; i++) {
        if (i <= 253 \ CHUNK_SIZE - 1 - (CHUNK_OLD-CHUNK_NEW)) {
            chunk2Num += pow * l00k4p[(CHUNK_OLD-CHUNK_NEW) + i];
        }
        pow *= 1<<CHUNK_SIZE;
    }

    component switcher = Switcher();
    switcher.cond <== 1 - sign;
    switcher.inp[0] <== chunk2Num * sign;
    switcher.inp[1] <== -chunk2Num * (1 - sign);
    out <== switcher.out[0];
}

//Use for values |in| <= (add value later)
template FloatIsNegative(){
    signal input inp;
    signal output out;

    component num2Bits = Num2Bits(254);

    num2Bits.inp <== inp;

    out <== num2Bits.out[253];

}

//returns sqrt(in) with half precision
//use only for precision 2**2k
//Works if in * in has <= 2k bits (out * out) <= 2k (out < k bits, k = range)
//abs(in - out * out) <= 2k+1 bits, (in - out * out)^2 <= 4k+2 bits. 4k + 2 < 254, 4k < 252, k < 63 bits.
template FloatSqrt(Len, Range) {
    assert(Range < 63);
    signal input inp;

    signal output out <-- sqrt(inp);

    component n2b = Num2Bits(Range);
    n2b.inp <== out;

    //|(out-1)*(out-1) - in| > |out * out - in| < |(out+1)*(out+1) - in|
    signal sq1 <== out * out - inp;
    signal sq2 <== (out-1) * (out-1) - inp;
    signal sq3 <== (out+1) * (out+1) - inp;

    component less1 = LessEqThan(Len);
    less1.inp[0] <== sq1 * sq1;
    less1.inp[1] <== sq2 * sq2;

    less1.out === 1;

    component less2 = LessEqThan(Len);
    less2.inp[0] <== sq1 * sq1;
    less2.inp[1] <== sq3 * sq3;

    less2.out === 1;
}

// calculates inverse (1 / in) of float in
template FloatInverse(Len, Range, prec){
    signal input inp;
    signal output out;
    
    out <-- inv(inp, prec);

    assert(Range < 63);

    component n2b = Num2Bits(Range);
    n2b.inp <== out;

    //|(out-1)*in - 2**(2prec)| > |out * in - 2**(2prec)| < |(out+1)*in - 2**(2prec)|
    signal sq1 <== out * inp - (1 << (2*prec));
    signal sq2 <== (out - 1) * inp - (1 << (2*prec));
    signal sq3 <== (out + 1) * inp - (1 << (2*prec));

    component less1 = LessEqThan(Len);
    less1.inp[0] <== sq1 * sq1;
    less1.inp[1] <== sq2 * sq2;

    less1.out === 1;

    component less2 = LessEqThan(Len);
    less2.inp[0] <== sq1 * sq1;
    less2.inp[1] <== sq3 * sq3;

    less2.out === 1;
}