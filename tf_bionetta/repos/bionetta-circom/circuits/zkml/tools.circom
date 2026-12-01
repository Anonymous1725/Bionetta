pragma circom 2.1.6;

include "../float/floatFunc.circom";

function getInverseFloat(value, prec) {
	return inv(value << prec, prec);
}