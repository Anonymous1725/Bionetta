pragma circom 2.1.6;

include "../int/arithmetic.circom";
include "../float/float.circom";


// Here are templates for matrix operations
// Use them only if u know what are u doing!!!
// To help with debug u can use this:
// var print = log_matrix(out, x1, x2);
// This will log your matrix out with dimmesions x1 x x2
// x2 < 40; can be changed in "./matrixFunc.circom"
//----------------------------------------------------------------------------------------------------------------------------
// Computes in1(n1xm1) X in2(n2xm2);
// There is check for m1 == n2, otherwise matrixes are unable to multiply
// Use the same template for matrix vector multiplication (n1, m1, m1, 1)
template MatrixMultiply(n1, m1, n2, m2){
    assert(m1 == n2);
    signal input in1[n1][m1];
    signal input in2[n2][m2];
    signal output out[n1][m2];
    
    component getSum[n1][m2];
    for (var i = 0; i < n1; i++){
        for (var j = 0; j < m2; j++){
            getSum[i][j] = GetSumOfNElements(m1);
            for (var k = 0; k < m1; k++){
                getSum[i][j].inp[k] <== in1[i][k] * in2[k][j];
            }
            out[i][j] <== getSum[i][j].out;
        }
    }
    
    // var print = log_matrix(out, n1, m2);
}


//multiplies vector of size n by matrix of size n*m
//return vector of size m
template VecMatrMul(n, m){
    signal input vec[n];
    signal input matr[n][m];
    signal output out[m];
    
    component sum[m];
    for (var j = 0; j < m; j++){
        sum[j] = GetSumOfNElements(n);
        for (var i = 0; i < n; i++){
            sum[j].inp[i] <== vec[i] * matr[i][j];
        }
        out[j] <== sum[j].out;
    }
}

template MatrVecMul(n, m, matr){
    signal input vec[m];
    signal output out[n];
    
    var sum[n];
    for (var j = 0; j < n; j++){
        sum[j] = 0;
        for (var i = 0; i < m; i++){
            sum[j] = sum[j] + vec[i] * matr[j][i];
        }
        out[j] <== sum[j];
    }
}

template VecAdd(n, in2){
    signal input in1[n];

    signal output out[n];
    for (var i = 0; i < n; i++) {
        out[i] <== in1[i] + in2[i];
    }
}

// Computes matrix * scalar multiplication
// in is matrix nxm
// scalar is scalar to multiply 
// out is matrix nxm
template MatrixScalarMult(n, m){
    signal input inp[n][m];
    signal input scalar;
    
    signal output out[n][m];
    
    for (var i = 0; i < n; i++){
        for (var j = 0; j < m; j++){
            out[i][j] <== inp[i][j] * scalar;
        }
    }
}

// Computes addition for 2 matrix in1 and in2 with n x m size
// out is matrix with each element is sum of elements from input matrices on the same poosition
template MatrixAddition(n, m){
    signal input in1[n][m];
    signal input in2[n][m];
    signal output out[n][m];
    
    for (var i = 0; i < n; i++){
        for (var j = 0; j < m; j++){
            out[i][j] <== in1[i][j] + in2[i][j];
        }
    }
}

// return transposed matrix
// 0 quadratic constraints, just copy constraints
// in is matrix n x m
// out is matrix m x n
template MatrixTranspose(n, m){
    signal input inp[n][m];
    signal output out[m][n];
    
    for (var i = 0; i < n; i++){
        for (var j = 0; j < m; j++){
            out[j][i] <== inp[i][j];
        }
    }
}

template FloatMatrixCutPrecision(n1, m1, precNew, precOld) {
    assert(precOld > precNew);
    signal input inp[n1][m1];
    component remPrec[n1][m1];
    signal output out[n1][m1];
    for(var i = 0; i < n1; i++) {
        for (var j = 0; j < m1; j++) {
            remPrec[i][j] = CutPrecision(precNew, precOld);
            remPrec[i][j].inp <== inp[i][j];
            out[i][j] <== remPrec[i][j].out;
        }
    }
}

template FloatVectorCutPrecision(n, precNew, precOld) {
    assert(precOld > precNew);
    signal input inp[n];
    component remPrec[n];
    signal output out[n];

    for(var i = 0; i < n; i++) {
        remPrec[i] = CutPrecision(precNew, precOld);
        remPrec[i].inp <== inp[i];
        out[i] <== remPrec[i].out;
    }
}

template FloatVectorLookupCutPrecision(n, precNew, precOld, CHUNK_SIZE) {
    assert(precOld > precNew);
    signal input inp[n];
    component remPrec[n];
    signal output out[n];

    for(var i = 0; i < n; i++) {
        remPrec[i] = LookupCutPrecision(precNew, precOld, CHUNK_SIZE);
        remPrec[i].inp <== inp[i];
        out[i] <== remPrec[i].out;
    }
}