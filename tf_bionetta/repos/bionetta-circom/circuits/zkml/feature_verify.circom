pragma circom 2.1.6;

include "../bitify/comparators.circom";
include "../int/arithmetic.circom";


template VerifyDist(SIZE) {
    signal input in1[SIZE];
    signal input in2[SIZE];
    signal input threshold;
    signal output out;

    component sum = GetSumOfNElements(SIZE);
    for (var i = 0; i < SIZE; i++) {
        sum.inp[i] <== (in1[i] - in2[i]) * (in1[i] - in2[i]);
    }

    component le = LessThan(253);
    le.inp[0] <== sum.out;
    le.inp[1] <== threshold;

    out <== le.out;
}