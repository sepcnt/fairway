//! Emit column comparisons or mirror-merge steps from the shared schedule.
use crate::{Expansion, parse};
use proc_macro2::{Ident, Span, TokenStream};
use quote::quote;

pub(crate) fn expand(tokens: TokenStream, mirror: bool) -> Expansion {
    let parse::Counted {
        count,
        body: emitter,
    } = syn::parse2::<parse::RowInput>(tokens)?;
    let rows = parse::row_count(&count)?;
    if emitter.is_empty() {
        return Err(syn::Error::new(count.span(), "expected a row callback"));
    }
    let pairs = fairytile_schedule::column_pairs(rows).unwrap();
    let mut body = TokenStream::new();
    let (name, bang) = match syn::parse2::<parse::Callback>(emitter.clone()) {
        Ok(parse::Callback(name)) => (name, quote!(!)),
        Err(_) => {
            let name = Ident::new("__fairytile_emit", Span::mixed_site());
            body.extend(quote! { let mut #name = (#emitter); });
            (name, TokenStream::new())
        }
    };
    let call = |a: usize, b: usize, align: Option<usize>| {
        let arg = mirror.then(|| match align {
            Some(i) => quote! { , ::core::option::Option::<usize>::Some(#i) },
            None => quote! { , ::core::option::Option::<usize>::None },
        });
        quote! { #name #bang (#a, #b #arg); }
    };
    if mirror {
        fairytile_schedule::merge_steps(rows, |a, b, align| body.extend(call(a, b, align)));
    } else {
        for &(a, b) in pairs {
            body.extend(call(a, b, None));
        }
    }
    if rows == 1 && bang.is_empty() {
        // Infer the zero-step closure's parameter types without calling it.
        let unused = call(0, 0, None);
        body.extend(quote! { if false { let () = #unused } });
    }
    Ok(quote! {{ #body }})
}
