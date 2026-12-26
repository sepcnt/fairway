from pathlib import Path
import shutil,json
base=Path('.github/criterion')
dst=Path('crates/duel')
src=Path('crates/fairway')
dst.mkdir(exist_ok=True)
(dst/'Cargo.toml').write_text((src/'Cargo.toml').read_text().replace('name = "fairway"', 'name = "duel"'))
d=dst/'src'
d.mkdir(exist_ok=True)
for module in ['sort','random','algo']:
    shutil.copytree(src/'src'/module,d/module,dirs_exist_ok=True)
mods='#![allow(dead_code, unused_imports)]\nmod sort; mod random; mod algo;\n'
for name,edits in json.loads((base/'bt.json').read_text()).items():
    sub=d/name
    shutil.copytree(src/'src/btree',sub,dirs_exist_ok=True)
    for path,old,new in edits:
        file=sub/path
        s=file.read_text()
        assert old in s,old
        file.write_text(s.replace(old,new))
    for p in sub.rglob('*.rs'):
        p.write_text(p.read_text().replace('crate::btree','crate::'+name))
    mods+='mod '+name+';\n'
(d/'main.rs').write_text(mods+(base/'bt.rs').read_text())
