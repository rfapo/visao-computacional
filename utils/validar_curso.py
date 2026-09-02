#!/usr/bin/env python3
"""
Validador de integridade e coerência do curso de Visão Computacional.

Executa quatro camadas de verificação sobre os notebooks de curso/ :

  1. ESTRUTURA   — JSON/nbformat válidos, kernelspec presente, nenhuma célula
                   markdown "achatada" (sem quebras de linha).
  2. IMAGENS     — todo arquivo referenciado existe no repositório, é um PNG/JPEG
                   real (magic bytes) e tem tamanho plausível (> 1 KB); URLs
                   externas respondem 200 com content-type de imagem.
  3. CDN         — compara o que o jsDelivr serve com o arquivo local e aponta
                   divergências (arquivo novo ainda não publicado, cache vazio,
                   404). Um 200 com content-length 0 é tratado como QUEBRADO.
  4. COERÊNCIA   — numeração de figuras sequencial por módulo (N.1, N.2, …),
                   toda <img> acompanhada de legenda "Figura N.M — … Fonte: …",
                   links de navegação apontando para arquivos existentes e
                   ausência de imagens duplicadas no mesmo módulo.

Uso:
    python3 utils/validar_curso.py            # tudo, exceto rede
    python3 utils/validar_curso.py --rede     # inclui verificação de URLs/CDN

Sai com código != 0 se houver qualquer problema — utilizável em CI.
A inspeção VISUAL (a imagem mostra o que a legenda afirma?) não é automatizável
por este script: gere folhas de contato e revise manualmente após trocar imagens.
"""
import argparse
import json
import glob
import os
import re
import subprocess
import sys

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CDN_RE = re.compile(r'rfapo/visao-computacional@main/(images/.+?)(?:\?|$)')
IMG_RE = re.compile(r'<img src="([^"]+)"')
FIG_RE = re.compile(r'<b>Figura ([\d]+)\.([\d]+)</b>')
NAV_RE = re.compile(r'\]\((\d\d_[^)#]+\.ipynb|README\.md)\)')

MAGIC = {b'\x89PNG': 'png', b'\xff\xd8\xff': 'jpeg', b'GIF8': 'gif',
         b'<svg': 'svg', b'RIFF': 'webp'}


def eh_imagem_real(path):
    with open(path, 'rb') as f:
        head = f.read(8)
    return any(head.startswith(m) for m in MAGIC)


def http_info(url):
    r = subprocess.run(
        ['curl', '-s', '-o', '/dev/null', '-w', '%{http_code} %{content_type} %{size_download}',
         '-L', '--max-time', '20', '-A', 'Mozilla/5.0', url],
        capture_output=True, text=True)
    partes = r.stdout.split()
    code = partes[0] if partes else '000'
    ctype = partes[1] if len(partes) > 1 else '?'
    size = int(partes[-1]) if partes and partes[-1].isdigit() else 0
    return code, ctype, size


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--rede', action='store_true',
                    help='verifica também URLs externas e o estado do CDN')
    args = ap.parse_args()

    os.chdir(RAIZ)
    problemas = []
    avisos = []

    notebooks = sorted(glob.glob('curso/*.ipynb'))
    if len(notebooks) != 10:
        avisos.append(f'esperava 10 notebooks, encontrei {len(notebooks)}')

    todas_urls = {}          # url -> [modulo, ...]
    for nb_path in notebooks:
        nome = os.path.basename(nb_path)
        mod = nome[:2].lstrip('0')

        # ---- 1. estrutura
        try:
            nb = json.load(open(nb_path))
        except Exception as e:
            problemas.append(f'{nome}: JSON inválido — {e}')
            continue
        try:
            import nbformat
            nbformat.validate(nbformat.read(nb_path, as_version=4))
        except ImportError:
            pass
        except Exception as e:
            problemas.append(f'{nome}: nbformat inválido — {e}')
        if 'kernelspec' not in nb.get('metadata', {}):
            avisos.append(f'{nome}: sem kernelspec')

        figuras = []
        urls_do_modulo = []
        for i, c in enumerate(nb['cells']):
            src = ''.join(c['source'])
            if c['cell_type'] != 'markdown':
                continue
            if len(src) > 400 and src.count('\n') == 0:
                problemas.append(f'{nome} célula {i}: markdown sem quebras de linha')
            # ---- 4. coerência: img sempre com legenda logo após
            for m in IMG_RE.finditer(src):
                urls_do_modulo.append(m.group(1))
                todas_urls.setdefault(m.group(1), []).append(mod)
                trecho = src[m.end():m.end() + 400]
                if '<b>Figura' not in trecho:
                    problemas.append(f'{nome} célula {i}: <img> sem legenda "Figura N.M" '
                                     f'({m.group(1)[-60:]})')
                if 'Fonte:' not in trecho:
                    problemas.append(f'{nome} célula {i}: figura sem crédito "Fonte:" '
                                     f'({m.group(1)[-60:]})')
            figuras += [(int(a), int(b)) for a, b in FIG_RE.findall(src)]
            for link in NAV_RE.findall(src):
                if not os.path.exists(f'curso/{link}'):
                    problemas.append(f'{nome} célula {i}: link quebrado {link}')

        # numeração sequencial
        seq = [b for a, b in figuras if str(a) == mod]
        if seq != list(range(1, len(seq) + 1)):
            problemas.append(f'{nome}: numeração de figuras fora de sequência: {seq}')
        errado = sorted({a for a, b in figuras if str(a) != mod})
        if errado:
            problemas.append(f'{nome}: figuras numeradas com módulo errado: {errado}')
        rep = {u for u in urls_do_modulo if urls_do_modulo.count(u) > 1}
        for u in rep:
            avisos.append(f'{nome}: imagem repetida no módulo ({u[-60:]})')

    # ---- 2. imagens locais
    for url in sorted(todas_urls):
        m = CDN_RE.search(url)
        if not m:
            continue
        local = m.group(1)
        if not os.path.exists(local):
            problemas.append(f'imagem inexistente no repositório: {local}')
        elif os.path.getsize(local) < 1024:
            problemas.append(f'imagem suspeita (<1KB, possivelmente vazia): {local}')
        elif not eh_imagem_real(local):
            problemas.append(f'arquivo não é imagem real (magic bytes): {local}')

    # imagens órfãs (no repo mas fora dos notebooks)
    referenciadas = {CDN_RE.search(u).group(1) for u in todas_urls if CDN_RE.search(u)}
    for p in sorted(glob.glob('images/**/*.*', recursive=True)):
        if p not in referenciadas and 'fotografo' not in p:
            avisos.append(f'imagem no repositório sem uso nos notebooks: {p}')

    # ---- 3. rede/CDN
    if args.rede:
        print('verificando URLs (rede)…')
        for url in sorted(todas_urls):
            code, ctype, size = http_info(url)
            ok = code == '200' and 'image' in ctype and size > 1024
            m = CDN_RE.search(url)
            if m:
                local = m.group(1)
                loc = os.path.getsize(local) if os.path.exists(local) else 0
                if not ok:
                    problemas.append(
                        f'CDN quebrado ({code}, {size}B) para {local} — '
                        f'local tem {loc}B: faça git push e purge '
                        f'(https://purge.jsdelivr.net/gh/rfapo/visao-computacional@main/{local})')
                elif loc and abs(size - loc) > loc * 0.5:
                    avisos.append(f'CDN difere do local ({size}B vs {loc}B): {local} — purge recomendado')
            elif not ok:
                problemas.append(f'URL externa quebrada ({code} {ctype} {size}B): {url[:90]}')

    # ---- relatório
    print()
    if avisos:
        print(f'⚠️  {len(avisos)} avisos:')
        for a in avisos:
            print('   -', a)
    if problemas:
        print(f'❌ {len(problemas)} problemas:')
        for p in problemas:
            print('   -', p)
        sys.exit(1)
    print('✅ Estrutura, imagens e coerência: nenhum problema encontrado.')


if __name__ == '__main__':
    main()
