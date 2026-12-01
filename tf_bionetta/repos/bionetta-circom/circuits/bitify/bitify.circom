pragma circom 2.1.6;

// Here is operation to convert number to bit array and bit array to number
//------------------------------------------------------------------------------------------------------------------------------------------------------------------

// Convert number to bit array of len
// We are checking if out[i] is a bit, so LEN + 1 constraints
template Num2Bits(LEN){
    assert(LEN <= 254);
    assert(LEN > 0);
    signal input inp;
    signal output out[LEN];
    for (var i = 0; i < LEN; i++) {
        out[i] <-- (inp >> i) & 1;
        if (i != LEN - 1){
            out[i] * (out[i] - 1) === 0;
        }
    }
    var sum;
    sum = out[0] * out[0];
    for (var i = 1; i < LEN; i++){
        sum = 2 ** i * out[i] + sum;
    }
    
    inp === sum;
}


//------------------------------------------------------------------------------------------------------------------------------------------------------------------
// Here bit check is not present, use only with bits else error will appear!!!
// No bit check so only 1 constarint
template Bits2Num(LEN){
    assert(LEN <= 253);
    assert(LEN > 0);
    signal input inp[LEN];
    signal output out;
    
    var sum;
    sum = inp[0];
    
    for (var i = 1; i < LEN; i++){
        sum = 2 ** i * inp[i] + sum;
    }
    out <== sum;
}