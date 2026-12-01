pragma circom 2.1.6;


function abs_in_bits(value) {
    var out[253];
    var x;
    if (0 - value > value) {
        value = -value;
    }
    for (var i = 0; i < 253; i++) {
        out[i] = (value >> i) & 1;
    }
    return out;
}

function abs_in_chunks(value) {
    var out[16];
    var x;
    if (0 - value > value) {
        value = -value;
    }
    for (var i = 0; i < 16; i++) {
        out[i] = (value >> (i * 15)) & ((1 << 15) - 1);
    }
    return out;
}

function abs(value) {
    if (0 - value > value) {
        value = -value;
    }
    return value;
}

function sqrt(value) {
    if (value == 0) {
        return 0;
    }
    var l = 1;
    var r = value;
    var res = (l + r) \ 2;
    while(l < r) {
        if (abs(res * res - value) > abs((res + 1) * (res + 1) - value)) {
            l = res;
            res = (l + r) \ 2 + (l + r) % 2;
        }
        else if (abs(res * res - value) > abs((res - 1) * (res - 1) - value)) {
            r = res;
            res = (l + r) \ 2;
        }
        else return res;
    }
    return res;
}

function inv(value, prec) {
    if (value == 0) {
        return 0;
    }
    var l = 1;
    var r = 1 << (2 * prec);
    var res = (l + r) \ 2;
    while(l < r) {
        if (abs(res * value - (1 << (2 * prec))) > abs((res + 1) * value - (1 << (2 * prec)))) {
            l = res;
            res = (l + r) \ 2 + (l + r) % 2;
        }
        else if (abs(res * value - (1 << (2 * prec))) > abs((res - 1) * value - (1 << (2 * prec)))) {
            r = res;
            res = (l + r) \ 2;
        }
        else return res;
    }
    return res;
}