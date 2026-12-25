#!/usr/bin/env bash
# Run from the repository root with the evaluation environment active.
set -euo pipefail
case "${1:-all}" in
    en|all|data|deepmistake) mode="${1:-all}" ;;
    *) echo "Usage: bash prepare.sh [en|all|data|deepmistake]" >&2; exit 2 ;;
esac
mkdir -p downloads ckpt
fetch() {
    local url=$1 file=$2
    if [[ ! -f "$file" ]]; then
        curl -fL --retry 3 "$url" -o "$file.part"
        mv "$file.part" "$file"
    fi
}
zenodo() {
    local record=$1 name=$2 dest=$3
    if [[ ! -d "$dest" ]]; then
        fetch "https://zenodo.org/records/$record/files/$name.zip?download=1" "downloads/$name.zip"
        local tmp
        tmp=$(mktemp -d downloads/extract.XXXXXX)
        python -m zipfile -e "downloads/$name.zip" "$tmp"
        test -d "$tmp/$name/data"
        mv "$tmp/$name" "$dest"
    fi
}
checkout() {
    local name=$1 repo=$2 revision=$3
    if [[ ! -d "downloads/$name/.git" ]]; then
        git clone --no-checkout "https://github.com/$repo.git" "downloads/$name"
    fi
    git -C "downloads/$name" checkout --detach "$revision"
}
copy_data() {
    if [[ ! -d "$2" ]]; then cp -R "$1" "$2"; fi
}

zenodo 7387261 dwug_en dwug_en12
if [[ $mode != en ]]; then
    zenodo 7389506 dwug_sv dwug_sv12
    zenodo 7441645 dwug_de dwug_de12
    zenodo 6433667 dwug_es dwug_es12
    zenodo 10023263 chiwug dwug_zh12
    checkout rushift akutuzov/rushifteval_public 96d48aab7612fde6a00232678f7a3379ec9d66da
    copy_data downloads/rushift/durel/rushifteval1 dwug_ru12
    copy_data downloads/rushift/durel/rushifteval2 dwug_ru23
    copy_data downloads/rushift/durel/rushifteval3 dwug_ru13
    checkout norwegian ltgoslo/nor_dia_change 6c3d6c96ecd3959230c55aa61c9da9685e3c2062
    copy_data downloads/norwegian/subset1 dwug_no12
    copy_data downloads/norwegian/subset2 dwug_no23
    python _prep_no.py
fi
if [[ $mode == deepmistake ]]; then
    checkout deepmistake nvanva/deepmistake 6b9bd7ba41b278270539e6236a2a3195b37ffdcc
    python -m pip install ./downloads/deepmistake
    if [[ ! -d ckpt/dm_enrues ]]; then
        fetch "https://zenodo.org/records/6562280/files/WIC+RSS+DWUG+XLWSD.zip?download=1" downloads/dm.zip
        tmp=$(mktemp -d downloads/dm.XXXXXX)
        python -m zipfile -e downloads/dm.zip "$tmp"
        test -f "$tmp/WIC+RSS+DWUG+XLWSD/local_config.json"
        test -f "$tmp/WIC+RSS+DWUG+XLWSD/pytorch_model.bin"
        mv "$tmp/WIC+RSS+DWUG+XLWSD" ckpt/dm_enrues
    fi
elif [[ $mode != data ]]; then
    fetch "https://zenodo.org/records/10829956/files/best_model.ckpt?download=1" ckpt/glm_semcor.ckpt
    echo "aee7475154a607866ea5ab7317a30a9daad752776d07e5a1317262c502ba844a  ckpt/glm_semcor.ckpt" | sha256sum -c -
    python -m nltk.downloader -q punkt
fi
