//! Small syntax shared by literal schedules; leave caller expressions opaque.
use proc_macro2::{Ident, TokenStream};
use syn::{
    LitInt, Result, Token,
    parse::{Parse, ParseStream},
};

pub struct Callback(pub Ident);
impl Parse for Callback {
    fn parse(input: ParseStream) -> Result<Self> {
        let name = input.parse()?;
        input.parse::<Token![!]>()?;
        Ok(Self(name))
    }
}
pub struct Counted<T> {
    pub count: LitInt,
    pub body: T,
}
impl<T: Parse> Parse for Counted<T> {
    fn parse(input: ParseStream) -> Result<Self> {
        let count = input.parse()?;
        input.parse::<Token![,]>()?;
        Ok(Self {
            count,
            body: input.parse()?,
        })
    }
}
pub fn row_count(n: &LitInt) -> Result<usize> {
    let v = n.base10_parse()?;
    if fairytile_schedule::column_pairs(v).is_some() {
        Ok(v)
    } else {
        Err(syn::Error::new(n.span(), "expected 1, 2, 4, 8, or 16 rows"))
    }
}
pub type RowInput = Counted<TokenStream>;
