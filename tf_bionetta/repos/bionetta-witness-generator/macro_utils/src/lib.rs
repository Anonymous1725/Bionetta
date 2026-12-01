use proc_macro::TokenStream;
use quote::quote;
use syn::{Data, Expr, Lit, LitStr, Type};

/// Macro for displaying precision (magnitude in bits) of biggest out element of certain layer.
/// ## Premises
/// This macro assumes that all field of struct implement `MaxPrecision` trait, which depends
/// on `TrackerSpecializator` trait. It implemented for some default types, altough should
/// be implemented manually for custom ones. Return `0` if precision of your type should not be tracked.
/// ## Expands to:
/// ```rust
/// #[cfg(feature = "prec_track")]
/// #[derive(DisplayPrecisions)]
/// struct PrecTrackTest {
///     pub a: u8,
///     pub b: Int256,
///     pub c: [Int256; 100],
///
///     pub layer1: Dense<100, 100>,
///     pub layer2: ActivationBlock!("ReLU", [100], 1, 2),
/// }
/// impl traits::prec_track::DisplayPrecisions for PrecTrackTest {
///    fn display_precisions(&self) {
///        {
///            ::std::io::_print(format_args!("PRECISIONS: \n\n"));
///        };
///        let precisions = [
///            self.a.max_precision(),
///            self.b.max_precision(),
///            self.c.max_precision(),
///            self.layer1.max_precision(),
///            self.layer2.max_precision(),
///        ];
///        let names = ["a", "b", "c", "layer1", "layer2"];
///        let field_types = [
///            "u8",
///            "Int256",
///            "[Int256; 100]",
///            "Dense < 100, 100 >",
///            "ActivationBlock! (\"ReLU\", [100], 1, 2)",
///        ];
///        let mut m: u32 = 0;
///        for i in 0..precisions.len() {
///            if precisions[i] > 0 {
///                {
///                    ::std::io::_print(
///                        format_args!(
///                            "{0} {1}: {2}\n",
///                            field_types[i],
///                            names[i],
///                            precisions[i],
///                        ),
///                    );
///                };
///            }
///        }
/// ```
#[proc_macro_derive(DisplayPrecisions)]
pub fn derive_display_precision(input: TokenStream) -> TokenStream {
    display_precision_aux(input.into()).into()
}

fn display_precision_aux(input: proc_macro2::TokenStream) -> proc_macro2::TokenStream {
    let data = syn::parse2::<syn::DeriveInput>(input).expect("parse");
    let name = data.ident;
    let mut calls: Vec<proc_macro2::TokenStream> = Vec::new();
    let mut field_names: Vec<LitStr> = Vec::new();
    let mut field_types_strs: Vec<LitStr> = Vec::new();

    if let Data::Struct(s) = data.data {
        let fields = &s.fields;

        fields.iter().for_each(|field| {
            let name = &field.ident;
            let field_type = &field.ty;
            calls.push(quote! {
                self.#name.max_precision()
            });
            let unwrapped = name.clone().unwrap();
            field_names.push(LitStr::new(
                &unwrapped.to_string(),
                proc_macro2::Span::call_site(),
            ));
            field_types_strs.push(LitStr::new(
                &(quote! {#field_type}.to_string()),
                proc_macro2::Span::call_site(),
            ));
        });

        let (g1, g2, w) = data.generics.split_for_impl();

        let out = quote! {

            impl #g1 traits::prec_track::DisplayPrecisions for #name #g2 #w {

                fn display_precisions(&self) {

                    println!("PRECISIONS: \n");
                    let precisions = [#(#calls),*];
                    let names = [#(#field_names),*];
                    let field_types = [#(#field_types_strs),*];
                    let mut m: u32 = 0;

                    for i in 0..precisions.len() {
                        if precisions[i] > 0 {
                            println!("{} {}: {}", field_types[i], names[i], precisions[i]);
                        }
                    }
                }
            }
        };

        return out;
    }
    panic!("Unexpected token");
}

#[proc_macro_derive(Lookupable, attributes(chunk_extractor))]
/// Macro for implementing `Lookupable` trait for your struct.
/// ## Premises
/// This macro assumes that you are using only one lookup table for your struct,
/// which means all underlying activations should use same `CHUNK_SIZE` parameter.
/// ## Usage
/// Mark all fields which implement `ChunkExtractor` trait with `#[chunk_extractor]` attribute.
/// Macro will loop over all fields of your struct, gather all chunks into global chunk vector and compute
/// their frequencies.
/// ## Example
/// ```rust
///type ReLU1 = ActivationBlock!("LookupReLU", [10], 1, 2, 15);
///type ReLU2 = ActivationBlock!("LookupReLU", [30], 1, 2, 15);
///
///#[derive(Lookupable)]
///struct MyTemplate {
///     layer1: Dense<100, 10>,
///     #[chunk_extractor]
///     layer2: ReLU1, // chunk extractor invoked
///     layer3: Dense<10, 30>,
///     #[chunk_extractor]
///     layer4: ReLU2 // chunk extractor invoked
///
///     chunks: [u32; 1200],
///     m: [u32; 1242]
/// }
/// ```
/// This code will expand to
/// ```rust
///impl traits::extractable::Lookupable for MyTemplate {
///    fn gather_chunks(&mut self) {
///        let mut sum = 0;
///        sum += ReLU1::CHUNKS_NUM;
///        sum += ReLU2::CHUNKS_NUM;
///        let mut chunks = &mut self.chunks;
///        let mut index: usize = 0;
///        self.layer2.write_chunks(chunks, &mut index);
///        self.layer4.write_chunks(chunks, &mut index);
///        let mut frequencies = &mut self.m;
///        for i in 0..sum {
///            frequencies[chunks[i] as usize] += 1;
///        }
///    }
///    fn chunks(&self) -> &[u32] {
///        &self.chunks
///    }
///    fn frequencies(&self) -> &[u32] {
///        &self.m
///    }
///}
/// ```
pub fn derive_lookupable(input: TokenStream) -> TokenStream {
    exctract_chunks_aux(input.into()).into()
}

fn exctract_chunks_aux(input: proc_macro2::TokenStream) -> proc_macro2::TokenStream {
    let data = syn::parse2::<syn::DeriveInput>(input).expect("parse");
    let name = data.ident;

    let mut chunk_nums: Vec<proc_macro2::TokenStream> = Vec::new();
    let mut chunk_gathering: Vec<proc_macro2::TokenStream> = Vec::new();
    let mut frq_updates: Vec<proc_macro2::TokenStream> = Vec::new();
    let mut chunks_view: Vec<proc_macro2::TokenStream> = Vec::new();

    if let Data::Struct(s) = data.data {
        let fields = &s.fields;

        fields.iter().for_each(|field| {
            let name = &field.ident;
            let ty = &field.ty;
            let has_chunks = field
                .attrs
                .iter()
                .any(|attr| attr.path().is_ident("chunk_extractor"));

            if has_chunks {
                chunk_gathering.push(quote! {
                    res.extend(self.#name.gather_chunks());
                });

                chunk_nums.push(quote! {
                    #ty::CHUNKS_NUM
                });

                frq_updates.push(quote! {
                    self.#name.update_frequencies(frequencies);
                });

                chunks_view.push(quote! {
                    res.extend(self.#name.chunks());
                });
            }
        });

        let out = quote! {

            impl traits::processing::Lookupable for #name {

                const CHUNKS_NUM: usize = {#(#chunk_nums)+*};

                fn gather_chunks(&self) -> Vec<u32> {

                    let mut res = Vec::with_capacity(Self::CHUNKS_NUM);
                    #(#chunk_gathering)*;
                    res
                }

                fn chunks(&self) -> Vec<&[u32]> {
                    let mut res = Vec::new();
                    #(#chunks_view)*;
                    res
                }

                fn update_frequencies(&self, frequencies: &mut [u32]) {
                    #(#frq_updates)*;
                }
            }
        };

        return out;
    }
    panic!("Unexpected token");
}

/// Macro for deriving `CircuitIntrospect` trait.
/// Intended for deriving over structs which reduce to integer types / arrays of integers
#[proc_macro_derive(CircuitIntrospect, attributes(skip_signal))]
pub fn derive_introspect(input: TokenStream) -> TokenStream {
    introspect_aux(input.into()).into()
}

fn introspect_aux(input: proc_macro2::TokenStream) -> proc_macro2::TokenStream {
    let data = syn::parse2::<syn::DeriveInput>(input).expect("parse");
    let name = data.ident;

    if let Data::Struct(s) = data.data {
        let mut field_counter: usize = 0;
        let mut signals_count: Vec<proc_macro2::TokenStream> = Vec::new();
        let mut push_impls: Vec<proc_macro2::TokenStream> = Vec::new();
        let mut introspect_impls: Vec<proc_macro2::TokenStream> = Vec::new();

        s.fields.iter().for_each(|field| {
            let skipped = field
                .attrs
                .iter()
                .any(|attr| attr.path().is_ident("skip_signal"));
            
            if !skipped {
                field_counter += 1;
                let fident = field.ident.clone().expect("field should have name");
                let field_type = &field.ty;
                let name_str = format!("{}", fident);

                push_impls.push(quote! {
                    <#field_type as traits::introspect::CircuitIntrospect>::flatten_circuit(&self.#fident, values);
                });

                signals_count.push(quote! {
                    <#field_type as traits::introspect::CircuitIntrospect>::signals_count()
                });

                introspect_impls.push(quote! {
                    <#field_type as traits::introspect::CircuitIntrospect>::introspect(#name_str, &mut node);
                });
            }

        });

        let (g1, g2, w) = data.generics.split_for_impl();
        let out = quote! {
            impl #g1 traits::introspect::CircuitIntrospect for #name #g2 #w {

                const LEAFS_COUNT: usize = #field_counter;

                fn signals_count() -> usize {
                    #(#signals_count)+*
                }

                fn get_node() -> CircuitNode {
                    CircuitNode::component(Self::LEAFS_COUNT, Self::signals_count())
                }

                fn flatten_circuit(&self, values: &mut Vec<Int256>) {
                    #(#push_impls)*
                }

                fn introspect(name: &str, root: &mut CircuitNode) {
                    let mut node = Self::get_node();

                    #(#introspect_impls)*

                    root.insert_leaf(name, node);
                }
            }
        };
        return out;
    }

    panic!("Unexpected token");
}
#[proc_macro_derive(CircuitIntrospectDynamic, attributes(skip_signal))]
pub fn derive_introspect_dyn(input: TokenStream) -> TokenStream {
    introspect_aux_dyn(input.into()).into()
}

fn introspect_aux_dyn(input: proc_macro2::TokenStream) -> proc_macro2::TokenStream {
    let data = syn::parse2::<syn::DeriveInput>(input).expect("parse");
    let name = data.ident;

    if let Data::Struct(s) = data.data {
        let mut field_counter: usize = 0;
        let mut signals_count: Vec<proc_macro2::TokenStream> = Vec::new();
        let mut push_impls: Vec<proc_macro2::TokenStream> = Vec::new();
        let mut introspect_impls: Vec<proc_macro2::TokenStream> = Vec::new();

        s.fields.iter().for_each(|field| {
            let skipped = field
                .attrs
                .iter()
                .any(|attr| attr.path().is_ident("skip_signal"));
            
            if !skipped {
                field_counter += 1;
                let fident = field.ident.clone().expect("field should have name");
                let field_type = &field.ty;
                let name_str = format!("{}", fident);

                push_impls.push(quote! {
                    <#field_type as traits::introspect::CircuitIntrospectDynamic>::flatten_circuit(&self.#fident, values);
                });

                signals_count.push(quote! {
                    <#field_type as traits::introspect::CircuitIntrospectDynamic>::signals_count(&self.#fident)
                });

                introspect_impls.push(quote! {
                    <#field_type as traits::introspect::CircuitIntrospectDynamic>::introspect(&self.#fident, #name_str, &mut node);
                });
            }

        });

        let (g1, g2, w) = data.generics.split_for_impl();
        let out = quote! {
            impl #g1 traits::introspect::CircuitIntrospectDynamic for #name #g2 #w {

                const LEAFS_COUNT: usize = #field_counter;

                fn signals_count(&self) -> usize {
                    #(#signals_count)+*
                }

                fn get_node(&self) -> CircuitNode {
                    CircuitNode::component(Self::LEAFS_COUNT, self.signals_count())
                }

                fn flatten_circuit(&self, values: &mut Vec<Int256>) {
                    #(#push_impls)*
                }

                fn introspect(&self, name: &str, root: &mut CircuitNode) {
                    let mut node = self.get_node();

                    #(#introspect_impls)*

                    root.insert_leaf(name, node);
                }
            }
        };

        return out;
    }

    panic!("Unexpected token");
}


#[allow(unused)]
fn get_dims(ty: &Type) -> [u32; 3] {
    let mut dims = Vec::with_capacity(3);
    let mut current = ty;

    for i in 0..3 {
        if let Type::Array(array) = current {
            let len_expr: Expr = array.len.clone();
            match len_expr {
                Expr::Lit(expr_lit) => {
                    if let Lit::Int(lit_int) = &expr_lit.lit {
                        dims.push(lit_int.base10_parse::<usize>().unwrap() as u32);
                    } else {
                        panic!("Array length is not an integer literal");
                    }
                }
                _ => panic!("Array length is not a literal"),
            }

            current = &*array.elem;
        }
    }

    if let Type::Array(array) = current {
        panic!("CircuitIntrospect derive error: only arrays up to 3 dimensions supported")
    }

    dims.reverse();

    let mut res = [0 as u32; 3];
    let len = dims.len();
    res[0..len].copy_from_slice(&dims[0..len]);
    res
}

#[allow(unused)]
#[cfg(test)]
mod tests {
    use quote::quote;

    use crate::{get_dims, introspect_aux};

    #[test]
    fn test_get_dims() {
        let input = quote! {
            #[derive(CircuitIntrospect)]
            pub struct Sdsd {
                arr: [[u8; 10]; 20]
            }

        };

        let out = introspect_aux(input);
    }
}
