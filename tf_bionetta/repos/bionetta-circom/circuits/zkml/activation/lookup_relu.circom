pragma circom 2.1.6;

template LookupReLU(CHUNK_NEW, CHUNK_OLD, CHUNK_SIZE) {
    assert (CHUNK_NEW <= CHUNK_OLD);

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

    out <== chunk2Num * sign;
    
}

template VectorLookupReLU(LENGTH, CHUNK_NEW, CHUNK_OLD, CHUNK_SIZE) {
    assert (CHUNK_NEW <= CHUNK_OLD);

    signal input inp[LENGTH];
    signal output out[LENGTH];
    component activation[LENGTH];

    for (var i = 0; i < LENGTH; i++) {
        activation[i] = LookupReLU(CHUNK_NEW, CHUNK_OLD, CHUNK_SIZE);
        activation[i].inp <== inp[i];
        out[i] <== activation[i].out;
    }
}


template TensorLookupReLU(WIDTH, HEIGHT, CHANNELS, CHUNK_NEW, CHUNK_OLD, CHUNK_SIZE) {
    assert (CHUNK_NEW <= CHUNK_OLD);

    signal input inp[CHANNELS][HEIGHT][WIDTH];
    signal output out[CHANNELS][HEIGHT][WIDTH];

    component activation[CHANNELS][HEIGHT][WIDTH];

    for (var i = 0; i < CHANNELS; i++) {
        for (var j = 0; j < HEIGHT; j++) {
            for (var k = 0; k < WIDTH; k++) {
                activation[i][j][k] = LookupReLU(CHUNK_NEW, CHUNK_OLD, CHUNK_SIZE);
                activation[i][j][k].inp <== inp[i][j][k];
                out[i][j][k] <== activation[i][j][k].out;
            }
        }
    }
}