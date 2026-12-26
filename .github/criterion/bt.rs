use std::{hint::black_box as bb,time::Instant};
fn time(name:&str,n:usize,f:&[&dyn Fn()->u64], count:usize){
    let expected=f[0]();
    for func in f {assert_eq!(func(),expected);}
    for r in 0..(4+10){
        let mut ts=vec![0.;f.len()];
        for j in 0..f.len(){
            let i=(r/2+if r%2==0{j}else{f.len()-j-1})%f.len();
            let func=bb(f[i]);
            let start=Instant::now();
            let result=func();
            let ns=start.elapsed().as_nanos() as f64 / count as f64;
            assert_eq!(result,expected);
            ts[i]=ns;
        }
        if r>=4{println!("S {name} {n} {ts:?}");}
    }
}
fn main(){
    for n in [10_000usize,100_000,300_000,1_000_000,4_000_000] {
        let keys:Vec<u64>=(1..=n as u64).map(|i|i*10).collect();
        let values:Vec<f64>=keys.iter().map(|k|(k*10) as f64).collect();
        let mut seed=0x94951da4c281u64;
        let queries:Vec<u64>=(0..65536).map(|_|{seed^=seed<<13;seed^=seed>>7;seed^=seed<<17;seed%((n as u64+1)*10)}).collect();
        let q=&queries;
        let pairs:Vec<_>=keys.iter().copied().zip(values.iter().copied()).collect();
        let passes=(2500000/n).max(2);
        let tree_set=tree::BTreeSet::from_sorted(&keys).unwrap(); let tree_map=tree::BTreeMap::from_sorted(&pairs).unwrap();
        use fearless_simd::Simd;
macro_rules! walk {
    ($tree:expr, $how:ident) => {
        &|| {let tree=bb(&$tree);let mut sum=0u64;for _ in 0..passes{
            walk!(@ $how, tree, sum);
        }sum}
    };
    (@ next, $tree:ident, $sum:ident) => {for (k,v) in $tree.iter(){$sum+=k as u64+v as u64;}};
    (@ fold, $tree:ident, $sum:ident) => {$sum=$tree.iter().fold($sum, |a,(k,v)|a+(k as u64+v as u64))};
    (@ prev, $tree:ident, $sum:ident) => {$sum=$tree.iter().previous($sum, |a,(k,v)|a+(k as u64+v as u64))};
    (@ caller, $tree:ident, $sum:ident) => {$sum=$tree.iter().caller($sum, |a,(k,v)|a+(k as u64+v as u64))};
    (@ oldtarget, $tree:ident, $sum:ident) => {$sum=$tree.iter().oldtarget($sum, |a,(k,v)|a+(k as u64+v as u64))};
    (@ nextleaf, $tree:ident, $sum:ident) => {$sum=$tree.iter().nextleaf($sum, |a,(k,v)|a+(k as u64+v as u64))};
    (@ two, $tree:ident, $sum:ident) => {$sum=$tree.iter().two($sum, |a,(k,v)|a+(k as u64+v as u64))};
    (@ four, $tree:ident, $sum:ident) => {$sum=$tree.iter().four($sum, |a,(k,v)|a+(k as u64+v as u64))};
    (@ alltwo, $tree:ident, $sum:ident) => {$sum=$tree.iter().alltwo($sum, |a,(k,v)|a+(k as u64+v as u64))};
    (@ allfour, $tree:ident, $sum:ident) => {$sum=$tree.iter().allfour($sum, |a,(k,v)|a+(k as u64+v as u64))};
    (@ visit, $tree:ident, $sum:ident) => {$tree.iter().for_each(|(k,v)|$sum+=k as u64+v as u64)};
    (@ full, $tree:ident, $sum:ident) => {fairytile::select_simd!(s, simd=>s.vectorize(#[inline(always)] || {walk!(@ next,$tree,$sum);}), scalar=>{walk!(@ next,$tree,$sum);})};
}

time("walk",n,&[walk!(tree_map,fold),walk!(tree_map,prev),walk!(tree_map,visit),walk!(tree_map,nextleaf),walk!(tree_map,two),walk!(tree_map,four),walk!(tree_map,alltwo),walk!(tree_map,allfour)],n*passes);
let narrow:Vec<u32>=keys.iter().map(|&v|v as u32).collect();
let vs:Vec<u64>=values.iter().map(|&v|v as u64).collect();
let nm=tree::BTreeMap::build_columns(&narrow,&vs,1.0);
time("u64",n,&[walk!(nm,fold),walk!(nm,prev),walk!(nm,visit),walk!(nm,nextleaf),walk!(nm,two),walk!(nm,four),walk!(nm,alltwo),walk!(nm,allfour)],n*passes);
    }
}