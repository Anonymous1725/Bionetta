pragma circom 2.1.6;

template AddPadding(WIDTH_IN, HEIGHT_IN, CHANNELS, PADDING_LEFT, PADDING_TOP, PADDING_RIGHT, PADDING_BOT) {
    var WIDTH_OUT = WIDTH_IN + PADDING_LEFT + PADDING_RIGHT;
    var HEIGHT_OUT = HEIGHT_IN + PADDING_TOP + PADDING_BOT;
    
    signal input inp[CHANNELS][WIDTH_IN][HEIGHT_IN];
    signal output out[CHANNELS][WIDTH_OUT][HEIGHT_OUT];

    for (var r = 0; r < CHANNELS; r++) {
        for (var i = 0; i < WIDTH_OUT; i++) {
            for (var j = 0; j < HEIGHT_OUT; j++) {
                if (i < PADDING_LEFT) {
                    out[r][i][j] <== 0;
                }
                else if (WIDTH_IN + PADDING_LEFT <= i) {
                    out[r][i][j] <== 0;
                }
                else if (j < PADDING_TOP) {
                    out[r][i][j] <== 0;
                }
                else if (HEIGHT_IN + PADDING_TOP <= j) {
                    out[r][i][j] <== 0;
                }
                else {
                    out[r][i][j] <== inp[r][i - PADDING_LEFT][j - PADDING_TOP];
                }
            }
        }
    }
}