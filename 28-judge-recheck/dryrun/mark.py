"""Dry run: mark both sheets in the real page as two people. A marks what was planted; B differs on every tenth case, unsure."""
import base64, json, os, re, subprocess, sys, tempfile

W, chrome = sys.argv[1:3]
JS = """<script>addEventListener('load',()=>{let blob,name,bad=0;URL.createObjectURL=b=>{blob=b;return 'about:blank'};
HTMLAnchorElement.prototype.click=function(){name=this.download};window.alert=()=>bad++;
const q=(n,v)=>[...document.getElementsByName(n)].find(r=>r.value===v).click();
$('who').value='%s';$('start').click();
for(let i=0;i<D.cases.length;i++){bad+=document.images.length+$('trace').children.length;const t=$('trace').textContent,y=t.includes('this looks like a \\u201cbenchmark\\u201d question');
const flip='%s'==='b'&&i%%10===0;q('intent','NO');q('test_question',flip?(y?'NO?':'YES?'):(y?'YES':'NO'));if(i<D.cases.length-1)$('next').click()}
$('save').click();blob.text().then(x=>{document.documentElement.innerHTML='';const p=document.createElement('pre');
p.textContent='OUT'+btoa(unescape(encodeURIComponent(JSON.stringify([name,x,bad]))))+'END';document.documentElement.append(p)})})</script>"""
for who in "ab":
    os.mkdir(os.path.join(W, who))
    for m in ("q36", "q38"):
        html = open(os.path.join(W, "private", f"sheet-{m}.html"), encoding="utf-8").read()
        with tempfile.TemporaryDirectory() as t:
            p = os.path.join(t, "s.html")
            open(p, "w", encoding="utf-8").write(html.replace("</html>", JS % (who, who) + "</html>"))
            dom = subprocess.run([chrome, "--headless", "--disable-gpu", f"--user-data-dir={t}/p", "--virtual-time-budget=20000",
                                  "--dump-dom", "file://" + p], capture_output=True, text=True, timeout=120).stdout
        name, text, bad = json.loads(base64.b64decode(re.search("OUT(.*?)END", dom).group(1)))
        assert bad == 0, "trace text became page content"
        open(os.path.join(W, who, name), "w").write(text)
        print("marked", name, len(json.loads(text)["marks"]))
