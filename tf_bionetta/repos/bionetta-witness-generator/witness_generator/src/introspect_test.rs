#[allow(unused)]
#[cfg(test)]
mod test {
    use macro_utils::{CircuitIntrospect, CircuitIntrospectDynamic};
    use traits::{
        domains::Int256,
        introspect::{CircuitIntrospect, CircuitNode},
        shaped_array::*,
    };

    #[derive(CircuitIntrospect)]
    struct Activation {
        x: Int256,
        y: Array<256, u8>,
    }
    #[derive(CircuitIntrospect)]
    struct Layer {
        inp: Array<10, Int256>,
        activation: Array<10, Activation>,
    }
    #[derive(CircuitIntrospect)]
    struct Main {
        image: Array2d<28, 28, Int256>,
        layer: Layer,
    }

    #[test]
    fn test_index_by_name() {
        let mut root = CircuitNode::component(1, 0);
        Main::introspect("main", &mut root);
        root.enumerate(&mut 0);

        let valid_signal = "main.layer.activation[2].y[128]";
        let non_existing_key = "main.layer.activation[6].imaginary[5]";
        let out_of_bounds = "main.image[28][29]";
        let signal_traversing = "main.image[0][21].imaginary";
        let missing_indexer = "main.layer.activation.x";

        let i1 = root.get_index(valid_signal);
        assert!(i1.is_ok(), "VALID SIGNAL FAILED");
        println!("valid signal index: {}", i1.unwrap());

        let i2 = root.get_index(non_existing_key);
        assert!(i2.is_err(), "ERROR CASE ASSERT FAILED");
        println!("{}", i2.err().unwrap());

        let i3 = root.get_index(out_of_bounds);
        assert!(i3.is_err(), "ERROR CASE ASSERT FAILED");
        println!("{}", i3.err().unwrap());

        let i4 = root.get_index(signal_traversing);
        assert!(i4.is_err(), "ERROR CASE ASSERT FAILED");
        println!("{}", i4.err().unwrap());

        let i5 = root.get_index(missing_indexer);
        assert!(i5.is_err(), "ERROR CASE ASSERT FAILED");
        println!("{}", i5.err().unwrap());
    }

    #[derive(CircuitIntrospectDynamic)]
    struct ActivationD {
        x: Int256,
        y: ShapedVec<u8>,
    }

    impl ActivationD {
        pub fn default() -> Self {
            ActivationD {
                x: Int256::ZERO,
                y: vec![0 as u8; 256].into(),
            }
        }
    }

    #[derive(CircuitIntrospectDynamic)]
    struct LayerD {
        inp: ShapedVec<Int256>,
        activation: ShapedVec<ActivationD>,
    }

    impl LayerD {
        pub fn default() -> Self {
            Self {
                inp: vec![Int256::ZERO; 10].into(),
                activation: vec![ActivationD::default()].into(),
            }
        }
    }

    struct MainD {
        image: ShapedVec2d<Int256>,
        layer: LayerD,
    }

    impl MainD {
        pub fn default() -> Self {
            Self {
                image: vec![vec![Int256::ZERO; 28]; 28].into(),
                layer: LayerD::default(),
            }
        }
    }

    #[test]
    fn test_introspect_dyn() {
        let mut root = CircuitNode::component(1, 0);
        Main::introspect("main", &mut root);
        root.enumerate(&mut 0);

        let valid_signal = "main.layer.activation[2].y[128]";
        let non_existing_key = "main.layer.activation[6].imaginary[5]";
        let out_of_bounds = "main.image[28][29]";
        let signal_traversing = "main.image[0][21].imaginary";
        let missing_indexer = "main.layer.activation.x";

        let i1 = root.get_index(valid_signal);
        assert!(i1.is_ok(), "VALID SIGNAL FAILED");
        println!("valid signal index: {}", i1.unwrap());

        let i2 = root.get_index(non_existing_key);
        assert!(i2.is_err(), "ERROR CASE ASSERT FAILED");
        println!("{}", i2.err().unwrap());

        let i3 = root.get_index(out_of_bounds);
        assert!(i3.is_err(), "ERROR CASE ASSERT FAILED");
        println!("{}", i3.err().unwrap());

        let i4 = root.get_index(signal_traversing);
        assert!(i4.is_err(), "ERROR CASE ASSERT FAILED");
        println!("{}", i4.err().unwrap());

        let i5 = root.get_index(missing_indexer);
        assert!(i5.is_err(), "ERROR CASE ASSERT FAILED");
        println!("{}", i5.err().unwrap());
    }
}
