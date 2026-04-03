# Regressão Linear com Feature Engineering e Normalização

Este projeto demonstra, de forma prática, como a **regressão linear** pode aprender padrões mais complexos quando utilizamos **feature engineering** e **normalização**.

O código cria conjuntos de dados artificiais, treina um modelo com **Gradient Descent** e mostra os resultados em gráficos.

---

## Objetivo

O objetivo deste projeto é mostrar três ideias importantes de Machine Learning:

1. Um modelo linear tem limitações quando recebe poucas features.
2. Com **feature engineering**, o modelo consegue representar curvas.
3. Com **normalização**, o treinamento se torna mais estável e eficiente.

---

## Conceitos Utilizados

### 1. Regressão Linear

A regressão linear tenta aprender uma função para aproximar os dados de entrada:

$$
\hat{y} = Xw + b
$$

Onde:

- $X$ representa a matriz de features
- $w$ representa os pesos do modelo
- $b$ representa o bias
- $\hat{y}$ representa o valor previsto

---

### 2. Gradient Descent

O treinamento do modelo é feito usando **Gradient Descent**, que ajusta os parâmetros aos poucos para minimizar o erro.

As atualizações são feitas pelas fórmulas:

$$
w := w - \alpha \frac{\partial J(w,b)}{\partial w}
$$

$$
b := b - \alpha \frac{\partial J(w,b)}{\partial b}
$$

Onde:

- $\alpha$ é a taxa de aprendizado
- $J(w,b)$ é a função de custo

---

### 3. Função de Custo

A função de custo usada no problema de regressão linear é:

$$
J(w,b) = \frac{1}{2m} \sum_{i=1}^{m} (\hat{y}^{(i)} - y^{(i)})^2
$$

Essa função mede o erro entre os valores previstos e os valores reais.

---

### 4. Feature Engineering

Feature engineering significa criar novas variáveis a partir das já existentes.

Neste projeto, as features criadas são:

$$
x, \quad x^2, \quad x^3
$$

Isso permite que um modelo linear represente relações não lineares.

Por exemplo, ao usar as features $x$ e $x^2$, o modelo aprende algo do tipo:

$$
\hat{y} = w_1x + w_2x^2 + b
$$

---

### 5. Normalização

A normalização utilizada no projeto é a **Z-Score Normalization**:

$$
X_{norm} = \frac{X - \mu}{\sigma}
$$

Onde:

- $\mu$ é a média da feature
- $\sigma$ é o desvio padrão da feature

A normalização é importante porque ajuda quando as colunas têm escalas muito diferentes, como:

- $x$
- $x^2$
- $x^3$

---

## O que o Código Faz

O código executa vários experimentos para mostrar o efeito das features e da normalização.

### Experimento 1 — Sem Feature Engineering

O modelo tenta aprender:

$$
y = 1 + x^2
$$

usando apenas a feature:

$$
X = [x]
$$

Nesse caso, o modelo só consegue aprender uma reta.  
Como os dados seguem uma curva, o ajuste fica ruim.

---

### Experimento 2 — Adicionando a Feature $x^2$

Agora o modelo recebe:

$$
X = [x, x^2]
$$

Com isso, ele ganha capacidade para aprender uma função quadrática e o ajuste melhora muito.

---

### Experimento 3 — Usando $x$, $x^2$ e $x^3$

Neste experimento, o modelo recebe:

$$
X = [x, x^2, x^3]
$$

Isso mostra como novas features aumentam a flexibilidade do modelo.

---

### Experimento 4 — Visualização das Features

O código também mostra gráficos separados para visualizar como cada feature se relaciona com a variável alvo $y$.

Isso ajuda a entender qual feature tem mais relação com o padrão dos dados.

---

### Experimento 5 — Comparação de Escalas

O projeto compara a amplitude das colunas antes e depois da normalização.

Exemplo:

- $x$ possui uma escala pequena
- $x^2$ possui uma escala maior
- $x^3$ possui uma escala ainda maior

Essas diferenças podem dificultar o treinamento com Gradient Descent.

---

### Experimento 6 — Features Normalizadas

Depois da normalização, o modelo treina com mais estabilidade usando:

$$
X = [x, x^2, x^3]
$$

normalizado pelo método Z-Score.

---

### Experimento 7 — Aproximação de Funções Mais Complexas

No final, o código tenta aproximar uma função mais complexa:

$$
y = \cos\left(\frac{x}{2}\right)
$$

usando features polinomiais.

Isso mostra que, mesmo usando regressão linear, é possível ajustar curvas mais elaboradas quando as features corretas são fornecidas.

---

## Tecnologias Utilizadas

- Python
- NumPy
- Matplotlib

---

## Como Executar

### Instale as dependências

```bash
pip install numpy matplotlib
