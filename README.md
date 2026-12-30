# CounterShiny-Yolo

**Direitos autorais** · Consulte [DIREITOS-AUTORAIS.md](./DIREITOS-AUTORAIS.md) e as condições de licenciamento da Ultralytics.

> **Projeto piloto em desenvolvimento**
>
> Versão experimental para testes. Os modelos foram avaliados com sprites sintéticos e ainda precisam de validação em partidas reais. Confira os recortes e as contagens.

Detector visual experimental para as Pokédex regionais de Kanto e Johto de FireRed e SoulSilver. O manifesto reúne 256 espécies únicas das listas regionais da PokéAPI. A lista inclui espécies regionais que podem exigir evolução ou troca e não garante disponibilidade em uma única versão ou partida.

O YOLO localiza candidatos e um classificador visual compara os recortes com as espécies selecionadas. O contador por texto está no repositório independente [CounterShiny](https://github.com/Lelet-Araujo/CounterShiny).

## Usar no Windows

1. Instale Python 3.12.
2. Abra `Instalar.cmd` e escolha CPU ou GPU NVIDIA. A opção GPU exige driver compatível com CUDA 12.8 e baixa pacotes grandes.
3. Abra `Iniciar.cmd`, escolha o Pokémon e a janela ou monitor visível, depois clique em Iniciar.

O programa usa CPU por padrão. Para inferência na GPU, execute `$env:SHINY_YOLO_DEVICE='0'` no PowerShell antes de abrir `Iniciar.cmd`. Evite cobrir a janela selecionada com a prévia. Os recortes podem ser salvos em `captures/`. A contagem aumenta uma vez por aparição e volta a aceitar depois de três leituras sem detecção. Use Zerar contagem para reiniciar o número.

## Reproduzir o treino

O piloto inclui pesos treinados com imagens sintéticas. Para recriar os dados e treinar novamente em GPU, abra `Treinar.cmd`. Ele baixa os sprites e pesos iniciais oficiais, gera exemplos e salva os novos pesos em `models/`. Os pesos completos anteriores são guardados em backup local. Dados, ambientes e resultados de treino não são enviados ao Git.

Pelo PowerShell, também é possível executar

    .\.venv\Scripts\python.exe preparar_piloto.py
    .\.venv\Scripts\python.exe gerar_dataset.py
    .\.venv\Scripts\python.exe baixar_pesos.py
    .\.venv\Scripts\python.exe treinar_todos.py --device 0 --replace
    .\.venv\Scripts\python.exe verificar_dataset.py
    .\.venv\Scripts\python.exe -m unittest discover -v

Use `--device cpu` para treino em CPU, que pode ser demorado. Para atualizar a lista regional, execute `selecionar_dex.py` e prepare os dados novamente em uma pasta limpa. A lista é obtida das Pokédex `kanto` e `updated-johto` da PokéAPI. A origem de cada espécie consta em `dex-piloto.json`.

## Limitações

Os exemplos usam sprites públicos da PokéAPI em fundos sintéticos. A validação compartilha os sprites de origem com o treino e pode superestimar a precisão. Imagens de batalha reais, sprites vistos por trás, animações, escalas e outros estilos precisam de avaliação própria. O modelo não determina o dono nem se o Pokémon é shiny. Uma previsão pode estar errada e recortes automáticos devem ser conferidos.

## Fontes

- Listas regionais e sprites de [PokéAPI](https://pokeapi.co/) e [repositório de sprites](https://github.com/PokeAPI/sprites).
- Treinamento e pesos iniciais de [Ultralytics](https://github.com/ultralytics/ultralytics). Consulte os termos e licenças dos respectivos projetos.
