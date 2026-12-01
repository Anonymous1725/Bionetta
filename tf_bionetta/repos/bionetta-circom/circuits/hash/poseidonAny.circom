pragma circom 2.1.6;

include "./poseidon.circom";

template PoseidonAny(nInputs) {
    signal input inp[nInputs];
    signal output out;

    if (nInputs < 17) {
        component pos;
        pos = Poseidon(nInputs);
        pos.inp <== inp;
        out <== pos.out;
    }
    else {
        if (nInputs % 16 == 0) {
            component pos[nInputs \ 16];
            for (var i = 0; i < nInputs \ 16; i++) {
                pos[i] = Poseidon(16);
                for (var j = 0; j < 16; j++) {
                    pos[i].inp[j] <== inp[j + 16 * i];
                }
            }
            component final_pos = PoseidonAny(nInputs \ 16);
            for (var i = 0; i < nInputs \ 16; i++) {
                final_pos.inp[i] <== pos[i].out;
            }
            out <== final_pos.out;
        }
        else {
            component pos[nInputs \ 16];
            for (var i = 0; i < nInputs \ 16; i++) {
                pos[i] = Poseidon(16);
                for (var j = 0; j < 16; j++) {
                    pos[i].inp[j] <== inp[j + 16 * i];
                }
            }
            component last_pos = Poseidon(nInputs % 16);
            for (var j = 0; j < nInputs % 16; j++) {
                last_pos.inp[j] <== inp[j + 16 * (nInputs \ 16)];
            }
            component final_pos = PoseidonAny(nInputs \ 16 + 1);
            for (var i = 0; i < nInputs \ 16; i++) {
                final_pos.inp[i] <== pos[i].out;
            }
            final_pos.inp[nInputs \ 16] <== last_pos.out;
            out <== final_pos.out;
        }
    }
}
