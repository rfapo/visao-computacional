# 🖼️ Fontes das Imagens do Curso

> Créditos e atribuições de todas as imagens utilizadas nos módulos do curso.

---

## 📝 Visão Geral

As imagens do curso vêm de três origens:

| Origem | Módulos | Hospedagem |
|--------|---------|------------|
| **Acervo do curso** — imagens didáticas reunidas para o material | 1, 2, 3, 4 | `images/moduloN/` (via jsDelivr CDN) |
| **Diagramas originais do curso** — criados especificamente para este material, com identidade visual própria | 4, 5, 6, 10 | `images/moduloN/` (via jsDelivr CDN) |
| **Fontes externas oficiais** — figuras canônicas de papers, repositórios e documentações | 7, 8, 9 | URLs originais, com crédito na legenda |

Cada figura nos notebooks possui **legenda numerada com indicação de fonte**.

---

## 🎨 Módulos 1–4: Acervo do Curso

Imagens didáticas hospedadas no próprio repositório (`images/modulo1` a `images/modulo4`), servidas via [jsDelivr](https://www.jsdelivr.com/):

```
https://cdn.jsdelivr.net/gh/rfapo/visao-computacional@main/images/moduloN/<arquivo>.png
```

Exceções com fonte externa identificada:

- **CS231n (Módulo 1)** — material do curso [CS231n da Stanford University](http://cs231n.stanford.edu/)
- **Capa Gonzalez & Woods (Módulo 2)** — [Pearson](https://www.pearson.com/us/higher-education/program/Gonzalez-Digital-Image-Processing-4th-Edition/PGM110167.html), uso educacional de referência bibliográfica

---

## 📐 Diagramas Originais do Curso

Os diagramas a seguir foram **criados especificamente para este curso** (matplotlib, identidade visual própria) e podem ser reutilizados livremente com atribuição ao curso:

### Módulo 1 — Introdução
- `processamento_vs_visao.png` — Processamento de imagem × visão computacional
- `bloco_residual.png` — O bloco residual da ResNet (skip connection)

### Módulo 2 — Processamento de Imagem
- `operacoes_geometricas.png` — Translação, rotação, escala e reflexão

### Módulo 3 — Deep Learning
- `funcoes_ativacao.png` — Curvas de ReLU, sigmoid e tanh

### Módulo 4 — Transfer Learning
- `aplicacoes_praticas.png` — Transfer learning na prática (4 domínios)

### Módulo 5 — Tarefas Fundamentais
- `comparacao_tarefas.png` — As três tarefas fundamentais
- `classificacao_imagens.png` — Pipeline de classificação
- `arquiteturas_classificacao.png` — VGG, ResNet, DenseNet, EfficientNet
- `deteccao_objetos.png` — Saída de um detector (boxes + classes + scores)
- `arquiteturas_deteccao.png` — Famílias R-CNN e YOLO/SSD
- `metricas_deteccao.png` — IoU e mAP
- `segmentacao_imagens.png` — Segmentação semântica, de instância e panóptica
- `arquiteturas_segmentacao.png` — U-Net, FCN, DeepLab
- `metricas_segmentacao.png` — Pixel accuracy, mIoU, Dice

### Módulo 6 — OCR
- `introducao_ocr.png` — Pipeline de OCR
- `evolucao_ocr.png` — Linha do tempo do OCR
- `tesseract_ocr.png` / `easyocr.png` / `paddleocr.png` — Fichas das ferramentas
- `tecnicas_preprocessamento.png` — Pré-processamento para OCR
- `desafios_ocr.png` — Desafios e mitigação
- `aplicacoes_praticas_ocr.png` — OCR no mercado

### Módulo 7 — GANs e VAEs
- `evolucao_geracao_sintetica.png` — Linha do tempo da geração sintética

### Módulo 8 — Vision Transformers
- `mecanismo_atencao.png` — O mecanismo de atenção (Q, K, V)

### Módulo 10 — Projeto Final
- `descricao_projeto_final.png` — Visão geral do sistema multimodal
- `arquitetura_sistema.png` — Arquitetura modular
- `tecnologias_utilizadas.png` — Stack tecnológico
- `resultados_analise.png` — Métricas por módulo
- `casos_uso.png` — Casos de uso avaliados
- `interface_web.png` / `dashboard_sistema.png` — Wireframes da interface Streamlit
- `aplicacoes_futuras.png` — Evolução do projeto

---

## ⚔️ Módulo 7: GANs e VAEs

**Framework adversarial (introdução)**
- Fonte: [TensorFlow — DCGAN Tutorial](https://www.tensorflow.org/tutorials/generative/dcgan)
- URL: `https://github.com/tensorflow/docs/blob/master/site/en/tutorials/generative/images/gan_diagram.png?raw=true`
- Licença: Apache 2.0

**Arquitetura GAN**
- Fonte: [Google Machine Learning Crash Course — GANs](https://developers.google.com/machine-learning/gan)
- URL: `https://developers.google.com/static/machine-learning/gan/images/gan_diagram.svg`
- Licença: CC BY 4.0

**Processo de treinamento adversarial**
- Fonte: [Thalles Silva — An intro to GANs](https://sthalles.github.io/intro-to-gans/)
- URL: `https://sthalles.github.io/assets/dcgan/GANs.png`
- Uso: educacional

**Autoencoder e VAE**
- Fonte: [Lil'Log — Lilian Weng (OpenAI)](https://lilianweng.github.io/posts/2018-08-12-vae/)
- URLs: `autoencoder-architecture.png`, `vae-gaussian.png`
- Crédito: Lilian Weng

---

## 🔍 Módulo 8: Vision Transformers

**Visualização de self-attention**
- Fonte: [The Illustrated Transformer — Jay Alammar](https://jalammar.github.io/illustrated-transformer/)
- URL: `https://jalammar.github.io/images/t/transformer_self-attention_visualization.png`
- Crédito: Jay Alammar; uso educacional com atribuição

**Arquitetura Transformer original**
- Fonte: Vaswani et al., 2017 — [Attention Is All You Need](https://arxiv.org/abs/1706.03762), via artigo educacional no Medium
- URL: `https://miro.medium.com/v2/resize:fit:1400/1*BHzGVskWGS_3jEcYYi6miQ.png`
- Uso: educacional, figura do paper original

**Arquitetura do Vision Transformer**
- Fonte: [Google Research — Vision Transformer](https://github.com/google-research/vision_transformer)
- URL: `https://raw.githubusercontent.com/google-research/vision_transformer/main/vit_figure.png`
- Crédito: Dosovitskiy et al. — [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929)
- Licença: Apache 2.0

---

## 🌐 Módulo 9: Foundation Models

**Amostras do Stable Diffusion (introdução)**
- Fonte: [CompVis — Stable Diffusion](https://github.com/CompVis/stable-diffusion)
- URL: `https://raw.githubusercontent.com/CompVis/stable-diffusion/main/assets/stable-samples/txt2img/merged-0006.png`
- Licença: CreativeML Open RAIL-M

**Arquitetura CLIP**
- Fonte: [OpenAI — CLIP](https://github.com/openai/CLIP)
- URL: `https://raw.githubusercontent.com/openai/CLIP/main/CLIP.png`
- Crédito: Radford et al. — [Learning Transferable Visual Models](https://arxiv.org/abs/2103.00020)
- Licença: MIT

**Arquitetura DALL·E 2 (unCLIP)**
- Fonte: [lucidrains/DALLE2-pytorch](https://github.com/lucidrains/DALLE2-pytorch)
- URL: `https://raw.githubusercontent.com/lucidrains/DALLE2-pytorch/main/dalle2.png`
- Crédito: Ramesh et al. — [Hierarchical Text-Conditional Image Generation](https://arxiv.org/abs/2204.06125)
- Licença: MIT

**Segment Anything (SAM)**
- Fonte: [Meta AI — Segment Anything](https://github.com/facebookresearch/segment-anything)
- URL: `https://raw.githubusercontent.com/facebookresearch/segment-anything/main/assets/model_diagram.png`
- Crédito: Kirillov et al. — [Segment Anything](https://arxiv.org/abs/2304.02643)
- Licença: Apache 2.0

---

## 📜 Declaração de Uso Justo (Fair Use)

As imagens de terceiros utilizadas neste material educacional são empregadas de acordo com os princípios de **uso justo** para fins educacionais:

1. **Propósito**: educação em nível de mestrado, sem fins lucrativos
2. **Quantidade**: uso limitado e necessário para ilustração de conceitos
3. **Efeito**: não substitui os trabalhos originais; complementa o aprendizado
4. **Atribuição**: todas as figuras mantêm crédito na legenda e link para a fonte

---

## 🙏 Agradecimentos

- **Google Research** — Vision Transformer e ML Crash Course
- **OpenAI** — CLIP
- **Meta AI Research** — Segment Anything
- **CompVis / Stability AI** — Stable Diffusion
- **Lilian Weng** — tutoriais do Lil'Log
- **Jay Alammar** — The Illustrated Transformer
- **d2l.ai** — Dive into Deep Learning
- **TensorFlow** — tutoriais de modelos generativos

---

## 📧 Contato

Se você é detentor de direitos autorais de alguma imagem e deseja que ela seja removida ou creditada de forma diferente, entre em contato pelas [issues do repositório](https://github.com/rfapo/visao-computacional/issues).

---

**Última atualização**: Setembro 2026
**Curso**: Visão Computacional — Mestrado
