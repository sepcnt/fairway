use crate::{
    Expansion,
    parse::{Callback, Counted},
};
use proc_macro2::TokenStream;
use quote::quote;

pub(crate) fn compile(input: TokenStream) -> Expansion {
    let Counted {
        count,
        body: Callback(name),
    } = syn::parse2(input)?;
    let n = count.base10_parse()?;
    if n > fairytile_schedule::MAX_UNROLL {
        return Err(syn::Error::new(count.span(), "at most 64 unrolled calls"));
    }
    let indices = 0..n;
    Ok(quote! {{#(#name!(#indices);)*}})
}
