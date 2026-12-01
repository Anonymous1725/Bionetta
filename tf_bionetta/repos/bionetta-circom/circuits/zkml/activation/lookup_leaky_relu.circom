pragma circom 2.1.6;


template LookupLeakyReLU(CHUNK_NEW, CHUNK_OLD, CHUNK_SIZE, SHIFT) {
    assert (CHUNK_NEW <= CHUNK_OLD);

    signal input inp;
    signal output out;
    signal lastBits[SHIFT];
    signal output l00k4p[(253 - SHIFT) \ CHUNK_SIZE];

    var absChunks[(253 - SHIFT) \ CHUNK_SIZE];

    var value = inp;
    if (0 - value > value) {
        value = -value;
    }
    // Num bits are divided to chunks as such
    // first (1 << CHUNK_SIZE) * (CHUNK_OLD - CHUNK_NEW) bits are chunked
    // second SHIFT bits are not chunked and constrained as bits
    // last bits are chunked also
    // |___|...|___|    _ _ _ _ _     |___|...|___|
    // chunks to cut    shift bits   chunks to leave
    var abs = 0;
    var pow = 1;
    for (var i = 0; i < CHUNK_OLD - CHUNK_NEW; i++) {
        absChunks[i] = (value >> (i * CHUNK_SIZE)) & ((1 << CHUNK_SIZE) - 1);
        l00k4p[i] <-- absChunks[i];
        abs += pow * l00k4p[i];
        pow *= 1<<CHUNK_SIZE;
    }

    for (var i = (CHUNK_OLD - CHUNK_NEW) * CHUNK_SIZE; i < (CHUNK_OLD - CHUNK_NEW) * CHUNK_SIZE + SHIFT; i++) {
        lastBits[i - (CHUNK_OLD - CHUNK_NEW) * CHUNK_SIZE] <-- (value >> i) & 1;
        lastBits[i - (CHUNK_OLD - CHUNK_NEW) * CHUNK_SIZE] * (lastBits[i - (CHUNK_OLD - CHUNK_NEW) * CHUNK_SIZE] - 1) === 0;
        abs += pow * lastBits[i - (CHUNK_OLD - CHUNK_NEW) * CHUNK_SIZE];
        pow *= 2;
    }

    for (var i = CHUNK_OLD - CHUNK_NEW; i < (253 - SHIFT) \ CHUNK_SIZE; i++) {
        absChunks[i] = (value >> (i * CHUNK_SIZE + SHIFT)) & ((1 << CHUNK_SIZE) - 1);
        l00k4p[i] <-- absChunks[i];
        abs += pow * l00k4p[i];
        pow *= 1<<CHUNK_SIZE;
    }

    (abs - inp)*(abs + inp) === 0;
    
    signal inv <-- (inp - abs) != 0 ? 1 / (inp - abs) : 0;
    
    signal sign <==  -(inp - abs) * inv + 1;
    (inp - abs) * sign === 0;

    var chunk2Num = 0;
    for (var i = 0; i < SHIFT; i++) {
        chunk2Num += (1 << i) * lastBits[i];
    }
    
    var chunk2NumA = 0;
    pow = 1;
    for (var i = 0; i < 253; i++) {
        if (i <= (253 - SHIFT) \ CHUNK_SIZE - 1 - (CHUNK_OLD-CHUNK_NEW)) {
            chunk2Num += (1<<SHIFT) * pow * l00k4p[(CHUNK_OLD-CHUNK_NEW) + i];
            chunk2NumA += pow * l00k4p[(CHUNK_OLD-CHUNK_NEW) + i];
        }
        pow += pow;
    }

    out <== (chunk2Num + chunk2NumA) * sign - chunk2NumA;
}

template VectorLookupLeakyReLU(LENGTH, CHUNK_NEW, CHUNK_OLD, CHUNK_SIZE, SHIFT) {
    assert (CHUNK_NEW <= CHUNK_OLD);

    signal input inp[LENGTH];
    signal output out[LENGTH];

    component activation[LENGTH];

    for (var i = 0; i < LENGTH; i++) {
        activation[i] = LookupLeakyReLU(CHUNK_NEW, CHUNK_OLD, CHUNK_SIZE, SHIFT);
        activation[i].inp <== inp[i];
        out[i] <== activation[i].out;
    }
}

template TensorLookupLLeakyReLU(WIDTH, HEIGHT, CHANNELS, CHUNK_NEW, CHUNK_OLD, CHUNK_SIZE, SHIFT) {
    assert (CHUNK_NEW <= CHUNK_OLD);

    signal input inp[CHANNELS][HEIGHT][WIDTH];
    signal output out[CHANNELS][HEIGHT][WIDTH];

    component activation[CHANNELS][HEIGHT][WIDTH];

    for (var i = 0; i < CHANNELS; i++) {
        for (var j = 0; j < HEIGHT; j++) {
            for (var k = 0; k < WIDTH; k++) {
                activation[i][j][k] = LookupLeakyReLU(CHUNK_NEW, CHUNK_OLD, CHUNK_SIZE, SHIFT);
                activation[i][j][k].inp <== inp[i][j][k];
                out[i][j][k] <== activation[i][j][k].out;
            }
        }
    }
}
