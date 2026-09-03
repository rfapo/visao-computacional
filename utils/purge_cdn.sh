#!/bin/bash
# Purga o cache do jsDelivr para TODAS as imagens do repositório referenciadas
# nos notebooks. Execute SEMPRE depois de um `git push` que altere imagens —
# o cache de @main dura ~12h e pode continuar servindo versões antigas/vazias.
#
# Uso:  bash utils/purge_cdn.sh

set -euo pipefail
cd "$(dirname "$0")/.."

# Nota: no JSON dos notebooks as aspas são escapadas (\"), então a URL termina
# em barra invertida se o padrão não a excluir — daí o [^"\\]* abaixo.
urls=$(grep -ho 'https://cdn\.jsdelivr\.net/gh/rfapo/visao-computacional@main/images/[^"\\]*' curso/*.ipynb | sort -u)

total=$(echo "$urls" | wc -l | tr -d ' ')
echo "Purgando $total imagens no jsDelivr..."

i=0
for url in $urls; do
    i=$((i + 1))
    purge="${url/cdn.jsdelivr.net/purge.jsdelivr.net}"
    status=$(curl -s -o /dev/null -w '%{http_code}' "$purge")
    printf '[%2d/%s] %s %s\n' "$i" "$total" "$status" "${url##*@main/}"
done

echo "Concluído. Valide com: python3 utils/validar_curso.py --rede"
