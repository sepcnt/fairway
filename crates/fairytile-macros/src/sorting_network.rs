//! Bind a shared comparison graph to registers or to the live prefix of a leaf tile.
use crate::{
    Expansion,
    parse::{Callback, row_count},
};
use fairytile_schedule::{MAX_LANES, NetworkOp, NetworkShape};
use proc_macro2::{Ident, Span, TokenStream};
use quote::{format_ident, quote};
use syn::{
    Error, LitInt, Result, Token, Type, parenthesized,
    parse::{ParseStream, Parser},
};

enum Storage {
    Registers(Ident),
    Memory { keys: Ident, memory: Ident },
}
struct Binding {
    ops: Type,
    storage: Storage,
}

struct Input {
    selector: Option<TokenStream>,
    rows: usize,
    lanes: usize,
    full_head: usize,
    binding: Binding,
}
fn field<T: syn::parse::Parse>(i: ParseStream, slot: &mut Option<T>, name: &Ident) -> Result<()> {
    if slot.is_some() {
        return Err(Error::new(name.span(), "duplicate network argument"));
    }
    *slot = Some(i.parse()?);
    Ok(())
}
impl Input {
    fn parse(i: ParseStream, family: bool) -> Result<Self> {
        let selector = if family {
            i.parse::<Token![match]>()?;
            let group;
            parenthesized!(group in i);
            let key: TokenStream = group.parse()?;
            i.parse::<Token![,]>()?;
            Some(key)
        } else {
            None
        };
        let (mut rows, mut lanes, mut head) = (None, None, None);
        let (mut ops, mut regs, mut keys, mut memory) = (None, None, None, None);
        while !i.is_empty() {
            let name: Ident = i.parse()?;
            i.parse::<Token![=]>()?;
            match (name.to_string().as_str(), family) {
                ("rows", false) | ("max_rows", true) => field(i, &mut rows, &name)?,
                ("lanes", false) | ("max_lanes", true) => field(i, &mut lanes, &name)?,
                ("full_head", false) => field(i, &mut head, &name)?,
                ("ops", _) => field(i, &mut ops, &name)?,
                ("keys", _) => field(i, &mut keys, &name)?,
                ("memory", _) => field(i, &mut memory, &name)?,
                ("registers", _) => field(i, &mut regs, &name)?,
                _ => return Err(Error::new(name.span(), "unknown network argument")),
            }
            if !i.is_empty() {
                i.parse::<Token![,]>()?;
            }
        }
        let rows = row_count(&rows.ok_or_else(|| i.error("missing row count"))?)?;
        let lanes: LitInt = lanes.ok_or_else(|| i.error("missing lane count"))?;
        let width: usize = lanes.base10_parse()?;
        if !width.is_power_of_two() || width > MAX_LANES {
            return Err(Error::new(lanes.span(), "expected 1, 2, 4, 8, or 16 lanes"));
        }
        let full_head = match head {
            Some(n) => {
                let n: LitInt = n;
                let h = n.base10_parse()?;
                if h > rows {
                    return Err(Error::new(n.span(), "full_head exceeds rows"));
                }
                h
            }
            None if family || regs.is_some() => 0,
            None => return Err(i.error("missing full_head")),
        };
        let storage = match (regs, keys, memory) {
            (Some(r), None, None) => Storage::Registers(r),
            (None, Some(keys), Some(Callback(memory))) => Storage::Memory { keys, memory },
            _ => return Err(i.error("expected registers, or keys and memory")),
        };
        Ok(Self {
            selector,
            rows,
            lanes: width,
            full_head,
            binding: Binding {
                ops: ops.ok_or_else(|| i.error("missing ops type"))?,
                storage,
            },
        })
    }
}
impl Binding {
    fn lower(&self, rows: usize, lanes: usize, full_head: usize) -> TokenStream {
        let ops = &self.ops;
        let mut load = TokenStream::new();
        let mut store = TokenStream::new();
        let mut regs = Vec::with_capacity(rows);
        let head = format_ident!("__fairytile_head", span = Span::mixed_site());
        let full = format_ident!("__fairytile_full", span = Span::mixed_site());
        let tail = format_ident!("__fairytile_tail", span = Span::mixed_site());
        if let Storage::Memory { keys, .. } = &self.storage {
            let n = lanes * full_head;
            load.extend(quote! {
                let (#head,#tail)=#keys.split_first_chunk_mut::<#n>().expect("full network prefix");
                let (#head,_)=#head.as_chunks_mut::<#lanes>();
                let (#full,#tail)=#tail.as_chunks_mut::<#lanes>();
            });
        }
        for row in 0..rows {
            match &self.storage {
                Storage::Registers(r) => regs.push(quote! {#r[#row]}),
                Storage::Memory { memory, .. } => {
                    let reg = format_ident!("__fairytile_row{row}", span = Span::mixed_site());
                    if row < full_head {
                        load.extend(quote! {let mut #reg=#memory!(load, &#head[#row]);});
                        store.extend(quote! {#memory!(store,#reg,&mut #head[#row]);});
                    } else {
                        let i = row - full_head;
                        let is_tail = quote!(#i == #full.len() && !#tail.is_empty());
                        load.extend(quote!{let mut #reg=if let ::core::option::Option::Some(words) = #full.get(#i){#memory!(load,words)}
                            else if #is_tail{#memory!(load_n,#tail)} else{#memory!(pad)};});
                        store.extend(quote!{if let ::core::option::Option::Some(words) = #full.get_mut(#i){#memory!(store,#reg,words);}
                            else if #is_tail{#memory!(store_n,#reg,#tail);}});
                    }
                    regs.push(quote!(#reg));
                }
            }
        }
        let mut body = TokenStream::new();
        NetworkShape::new(rows, lanes).unwrap().operations(|op| {
            body.extend(match op {
                NetworkOp::Sort2(a, b) => {
                    let (a, b) = (&regs[a], &regs[b]);
                    quote! {(#a,#b)=<#ops>::sort2(#a,#b);}
                }
                NetworkOp::ReverseKeys { row, xor } => {
                    let r = &regs[row];
                    quote! {#r=<#ops>::reverse_keys::<#xor>(#r);}
                }
                NetworkOp::SortPairsReverse { row, xor } => {
                    let r = &regs[row];
                    quote! {#r=<#ops>::sort_pairs_reverse::<#xor>(#r);}
                }
                NetworkOp::SortPairsDistance { row, distance } => {
                    let r = &regs[row];
                    quote! {#r=<#ops>::sort_pairs_distance::<#distance>(#r);}
                }
            });
        });
        quote! {{#load #body #store}}
    }
}
pub(crate) fn compile(tokens: TokenStream) -> Expansion {
    let i = (|p: ParseStream| Input::parse(p, false)).parse2(tokens)?;
    Ok(i.binding.lower(i.rows, i.lanes, i.full_head))
}
pub(crate) fn family(tokens: TokenStream) -> Expansion {
    let i = (|p: ParseStream| Input::parse(p, true)).parse2(tokens)?;
    let selector = i.selector.unwrap();
    let mut arms = TokenStream::new();
    for h in 0..=i.rows.ilog2() {
        for w in 0..=i.lanes.ilog2() {
            let (rows, lanes) = (1usize << h, 1usize << w);
            if rows * lanes == 1 && matches!(i.binding.storage, Storage::Memory { .. }) {
                continue;
            }
            let body = i.binding.lower(rows, lanes, rows / 2);
            arms.extend(quote! {(#lanes,#rows)=>#body,});
        }
    }
    Ok(quote! {match (#selector){#arms _=>::core::unreachable!("unsupported network shape"),}})
}
