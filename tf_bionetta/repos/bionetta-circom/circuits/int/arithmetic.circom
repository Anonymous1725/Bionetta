pragma circom 2.1.6;

include "../bitify/comparators.circom";
include "../bitify/bitify.circom";
include "../utils/switcher.circom";

 
//----------------------------------------------------------------------------------------------------------------------------------------------------------------
// Some templates for num operations


// Get sum of N elements with 1 constraint.
// Use this instead of a + b + ... + c;
// Circom will drop linear constraints because of optimisation
template GetSumOfNElements(N) { 
    signal input inp[N];
    signal output out;
    
    var sum = 0;
    
    for (var i = 0; i < N; i++){
        sum += inp[i];
    }
    
    out <== sum;
}