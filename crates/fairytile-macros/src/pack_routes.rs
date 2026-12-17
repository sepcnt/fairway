//! Translate Pack8 / Pack16's field runs to literal shifts in a caller-owned row.
use crate::Expansion;
use proc_macro2::{Group, Ident, TokenStream};
use quote::quote;
use syn::{
    LitInt, Result, Token,
    parse::{Parse, ParseStream},
};

struct Input {
    word: LitInt,
    bits: Ident,
    inverse: Ident,
    store: Ident,
    context: Group,
    gather_msb: bool,
}
impl Parse for Input {
    fn parse(i: ParseStream) -> Result<Self> {
        let word = i.parse()?;
        i.parse::<Token![,]>()?;
        let bits = i.parse()?;
        i.parse::<Token![,]>()?;
        let inverse = i.parse()?;
        i.parse::<Token![,]>()?;
        let store = i.parse()?;
        i.parse::<Token![,]>()?;
        let context = i.parse()?;
        let gather_msb = if i.is_empty() {
            false
        } else {
            i.parse::<Token![,]>()?;
            let mode: Ident = i.parse()?;
            if mode != "gather_high_bits" {
                return Err(syn::Error::new(mode.span(), "expected gather_high_bits"));
            }
            true
        };
        Ok(Self {
            word,
            bits,
            inverse,
            store,
            context,
            gather_msb,
        })
    }
}
pub(crate) fn compile(input: TokenStream) -> Expansion {
    let Input {
        word,
        bits,
        inverse,
        store,
        context,
        gather_msb,
    } = syn::parse2(input)?;
    let width = word.base10_parse()?;
    if !matches!(width, 8 | 16) {
        return Err(syn::Error::new(
            word.span(),
            "expected an 8- or 16-bit word",
        ));
    }
    let word = width;
    let mut arms = TokenStream::new();
    for fields in 1..=word {
        let routes = fairytile_schedule::pack_routes(word, fields).unwrap();
        for unpack in [false, true] {
            let mut body = TokenStream::new();
            for dst in 0..if unpack { word } else { fields } {
                if gather_msb
                    && unpack
                    && word == 16
                    && fields + 1 == word
                    && let Some(rows) = high_bit_rows(routes, word, dst, fields)
                {
                    let top = word - 1;
                    let tree = concat_bits(&rows);
                    body.extend(quote! { #store!(#context; #dst; high_bits(#top, #tree)); });
                    continue;
                }
                let pieces = routes.iter().filter_map(|&route| {
                    let fairytile_schedule::PackShift {
                        src,
                        dst: row,
                        right,
                        left,
                        mask,
                    } = route.shift(word, unpack);
                    if row != dst {
                        return None;
                    }
                    Some(quote! { (#src, #right, #left, #mask) })
                });
                let ordinary = quote! { #store!(#context; #dst; #(#pieces,)*); };
                if gather_msb
                    && unpack
                    && word == 8
                    && fields == 7
                    && let Some(rows) = high_bit_rows(routes, word, dst, fields)
                {
                    let shifts = (1..=fields).rev();
                    body.extend(quote! {
                        #[cfg(target_arch = "aarch64")]
                        #store!(#context; #dst; byte_spill(#((#rows, #shifts)),*));
                        #[cfg(not(target_arch = "aarch64"))]
                        { #ordinary }
                    });
                } else {
                    body.extend(ordinary);
                }
            }
            arms.extend(quote! { (#fields, #unpack) => { #body }, });
        }
    }
    Ok(quote! { match (#bits, #inverse) { #arms _ => ::core::unreachable!(), } })
}

// A spill row made entirely of packed MSBs can share one extraction rule.
fn high_bit_rows(
    routes: &[fairytile_schedule::PackRoute],
    word: usize,
    row: usize,
    fields: usize,
) -> Option<Vec<usize>> {
    let mut parts: Vec<_> = routes
        .iter()
        .filter(|r| usize::from(r.raw_row) == row)
        .collect();
    if parts.len() != fields {
        return None;
    }
    parts.sort_unstable_by_key(|route| route.raw_bit);
    let mut rows = Vec::with_capacity(fields);
    for (position, route) in parts.into_iter().enumerate() {
        if route.bits != 1
            || usize::from(route.packed_bit) + 1 != word
            || usize::from(route.raw_bit) != position
        {
            return None;
        }
        rows.push(usize::from(route.packed_row));
    }
    Some(rows)
}

fn concat_bits(rows: &[usize]) -> TokenStream {
    if let [src] = rows {
        return quote! { (#src) };
    }
    let width = rows.len() / 2;
    let lo = concat_bits(&rows[..width]);
    let hi = concat_bits(&rows[width..]);
    quote! { (#width, #lo, #hi) }
}
