pragma circom 2.1.6;

include "./bitify.circom";

// Comparators for numbers
// Compare equality costs 2 constarints, this is "cheap" operation
// Compare 2 nums (>, >=, <, <=) forces us to bitify it, so it is more "expensive" operation, try to reduce it usage if u can
//------------------------------------------------------------------------------------------------------------------------------------------------------------

// Compare in to zero, out is 0 or 1
template IsZero() {
    signal input inp;
    signal output out;
    
    signal inv;
    
    inv <-- inp != 0 ? 1 / inp : 0;
    
    out <==  -inp * inv + 1;
    inp * out === 0;
}

// Compare in[0] to in[1], out is 0 or 1
template IsEqual() {
    signal input inp[2];
    signal output out;
    
    component isZero = IsZero();
    
    isZero.inp <== inp[1] - inp[0];
    
    isZero.out ==> out;
}

// Compare in[0] to in[1], out is 0 or 1 if enabled == 1 or always 0 if enabled == 0
template ForceEqualIfEnabled() {
    signal input enabled;
    signal input inp[2];
    
    component isEqual = IsEqual();
    isEqual.inp <== inp;
    (1 - isEqual.out) * enabled === 0;
}

// Compare in[0] < in[1], out is 0 or 1
template LessThan(LEN) {
    assert(LEN <= 253);
    signal input inp[2];
    signal output out;
    
    component n2b = Num2Bits(LEN + 1);
    
    n2b.inp <== inp[0] + (1 << LEN) - inp[1];
    
    out <== 1 - n2b.out[LEN];
}

// Compare in[0] <= in[1], out is 0 or 1
template LessEqThan(LEN) {
    signal input inp[2];
    signal output out;
    
    component lessThan = LessThan(LEN);
    
    lessThan.inp[0] <== inp[0];
    lessThan.inp[1] <== inp[1] + 1;
    lessThan.out ==> out;
}

// Compare in[0] > in[1], out is 0 or 1
template GreaterThan(LEN) {
    signal input inp[2];
    signal output out;
    
    component lt = LessThan(LEN);
    
    lt.inp[0] <== inp[1];
    lt.inp[1] <== inp[0];
    lt.out ==> out;
}

// Compare in[0] >= in[1], out is 0 or 1
template GreaterEqThan(LEN) {
    signal input inp[2];
    signal output out;
    
    component lt = LessThan(LEN);
    
    lt.inp[0] <== inp[1];
    lt.inp[1] <== inp[0] + 1;
    lt.out ==> out;
}

