# bionetta-circom
Circom Implementation of R1CS-friendly Neural Network Layers

Repository presents library and tool for generating circuits that prove neural network execution which satisfy bionetta structure

In test folder you can find examples of circuits which prove neural networks execution or layers work. You can compile circuits with ```circom ${CIRCUIT_FILE} --r1cs --sym --wasm -o ${BUILD_DIR} --O2``` command

Also presented circuits for creating r1cs for circuits with lookups. WIP: change weights precision for zkLivenessLookup 

Supported layers:
- EdLightConv2D
- SeHeavyBlock
- Conv2D(w/o activation)
- DeepthwiseConv2d(w/o activation)
- BatchNormalization
- Dense
- AvgPooling2D
- SumPooling2D
- Flatten
- L2UnitNormalization
- Activation over tensor or vector
- SkipLayer
- GlobalAveragePooling2D

Supported activations:
- ReLU
- LeakyReLU ($\alpha = 2^{-s}$)
- ReLU6
- HardSigmoid
