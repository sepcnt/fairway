//! Compile literal Fairytile schedules into the caller's SIMD context.
#![forbid(unsafe_code)]

mod pack_routes;
mod parse;
mod rows;
mod sorting_network;
mod unroll;

use proc_macro::TokenStream;
use proc_macro2::TokenStream as Tokens;
#[cfg(test)]
use quote::quote;

type Expansion = syn::Result<Tokens>;

fn emit(input: TokenStream, compile: impl FnOnce(Tokens) -> Expansion) -> TokenStream {
    compile(input.into())
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// `sort_columns!(rows, callback!)` emits literal row pairs in Highway order.
#[proc_macro]
pub fn sort_columns(input: TokenStream) -> TokenStream {
    emit(input, |input| rows::expand(input, false))
}

/// `merge_rows!(rows, callback!)` emits row pairs and the optional row to reverse.
#[proc_macro]
pub fn merge_rows(input: TokenStream) -> TokenStream {
    emit(input, |input| rows::expand(input, true))
}

/// Lower a fixed tile: `rows, lanes, full_head, ops, keys, memory` are named arguments.
#[proc_macro]
pub fn sorting_network(input: TokenStream) -> TokenStream {
    emit(input, sorting_network::compile)
}

/// Lower power-of-two tiles selected by `match (lanes, rows)`, with named limits and bindings.
#[proc_macro]
pub fn base_case_networks(input: TokenStream) -> TokenStream {
    emit(input, sorting_network::family)
}

/// Emit literal shifts and masks for each row of a narrow packed layout.
#[proc_macro]
pub fn pack_routes(input: TokenStream) -> TokenStream {
    emit(input, pack_routes::compile)
}

/// `unroll!(count, callback!)` emits literal indices, not a Highway Unroller loop.
#[proc_macro]
pub fn unroll(input: TokenStream) -> TokenStream {
    emit(input, unroll::compile)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_network_arguments_at_parse_time() {
        for (input, expected) in [
            (
                quote!(rows = 3, lanes = 8, ops = L, registers = r),
                "expected 1, 2, 4, 8, or 16 rows",
            ),
            (
                quote!(rows=4, lanes=8, full_head=5, ops=L, keys=k, memory=m!),
                "full_head exceeds rows",
            ),
            (
                quote!(rows = 4, rows = 2, lanes = 8, ops = L, registers = r),
                "duplicate network argument",
            ),
            (
                quote!(rows = 4, lanes = 8, ops = L, key = k),
                "unknown network argument",
            ),
        ] {
            assert_eq!(
                sorting_network::compile(input).unwrap_err().to_string(),
                expected
            );
        }
        assert!(pack_routes::compile(quote!(32, BITS, INVERSE, store, (ctx))).is_err());
    }

    #[test]
    fn two_by_two_lowers_to_literal_row_operations() {
        let output =
            sorting_network::compile(quote!(rows = 2, lanes = 2, ops = L, registers = r)).unwrap();
        let expected = quote! {{
            (r[0usize], r[1usize]) = <L>::sort2(r[0usize], r[1usize]);
            r[1usize] = <L>::reverse_keys::<1usize>(r[1usize]);
            (r[0usize], r[1usize]) = <L>::sort2(r[0usize], r[1usize]);
            r[0usize] = <L>::sort_pairs_reverse::<1usize>(r[0usize]);
            r[1usize] = <L>::sort_pairs_reverse::<1usize>(r[1usize]);
        }};
        assert_eq!(output.to_string(), expected.to_string());
    }
}
