# Exemplo de saída de um treinamento de 3 épocas

# Época 0
## Peso/viés camada 0  
Época: 0, peso: [[-0.00748682] [ 0.5364436 ]], viés: [-0.82304513 -0.735939 ]  

## Peso/viés camada 2 
Época: 0, peso: [[-0.27234524 0.1896159 ] [-0.01401001 0.56065756]], viés: [-0.06275153 0.12855275] 

## Peso/viés camada 4
Época: 0, peso: [[-0.2136969 -0.03355654]], viés: [0.01386743] 

Saída da rede: tensor([[0.0096]], device='xpu:0', grad_fn=<AddmmBackward0>) 
Valor da perda: 0.9809839129447937 

## Gradientes do peso/viés camada 0
Época: 0, gradiente do peso: [[0.] [0.]], gradiente do viés: [0. 0.]   

## Gradientes do peso/viés camada 2
Época: 0, gradiente do peso: [[0. 0.] [0. 0.]], gradiente do viés: [0. 0.0664719]   
 
## Gradientes do peso/viés camada 4
Época: 0, gradiente do peso: [[ 0. -0.2546492]], gradiente do viés: [-1.9808927]   
Taxa de aprendizado: 0.01  

############################################# 

# Época 1
## Peso/viés camada 0  
Época: 1, peso: [[-0.00748682] [ 0.5364436 ]], viés: [-0.82304513 -0.735939 ]   
## Peso/viés camada 2 
Época: 1, peso: [[-0.27234524 0.1896159 ] [-0.01401001 0.56065756]], viés: [-0.06275153 0.12788802]   
## Peso/viés camada 4
Época: 1, peso: [[-0.2136969 -0.03101004]], viés: [0.03367636]   

Saída da rede: tensor([[0.0297]], device='xpu:0', grad_fn=<AddmmBackward0>)   
Valor da perda: 0.9414616823196411   

## Gradientes do peso/viés camada 0
Época: 1, gradiente do peso: [[0.] [0.]], gradiente do viés: [0. 0.]   
## Gradientes do peso/viés camada 2  
Época: 1, gradiente do peso: [[0. 0.] [0. 0.]], gradiente do viés: [0. 0.06017744]     
## Gradientes do peso/viés camada 4
Época: 1, gradiente do peso: [[ 0. -0.2481768]], gradiente do viés: [-1.9405789]   
Taxa de aprendizado: 0.01 

############################################# 

# Época 2
## Peso/viés camada 0  
Época: 2, peso: [[-0.00748682] [ 0.5364436 ]], viés: [-0.82304513 -0.735939 ] 

## Peso/viés camada 2 
Época: 2, peso: [[-0.27234524 0.1896159 ] [-0.01401001 0.56065756]], viés: [-0.06275153 0.12728626]   
## Peso/viés camada 4
Época: 2, peso: [[-0.2136969 -0.02852828]], viés: [0.05308215] 

Saída da rede: tensor([[0.0495]], device='xpu:0', grad_fn=<AddmmBackward0>) 
Valor da perda: 0.9035436511039734 

## Gradientes do peso/viés camada 0  
Época: 2, gradiente do peso: [[0.] [0.]], gradiente do viés: [0. 0.]   
## Gradientes do peso/viés camada 2  
Época: 2, gradiente do peso: [[0. 0.] [0. 0.]], gradiente do viés: [0. 0.05423506]   
## Gradientes do peso/viés camada 4
Época: 2, gradiente do peso: [[ 0. -0.24198368]], gradiente do viés: [-1.9010983] 
Taxa de aprendizado: 0.01
#############################################


**Texto gerado com IA (adaptado):**  

# 1. Por que os pesos e vieses são vetores com dois valores?

Observando os pesos:

- Camada 0 (entrada → primeira camada oculta):

```
peso: [[-0.00748682]
       [ 0.5364436 ]]
viés: [-0.82304513 -0.735939]
```  


- Camada 2 (camada oculta → próxima camada):
```  
peso: [[-0.27234524  0.1896159 ]
       [-0.01401001  0.56065756]]
viés: [-0.06275153  0.12855275]
```  

- Camada 4 (última camada → saída):
```  
peso: [[-0.2136969  -0.03355654]]
viés: [0.01386743]
```  

### Cada camada Linear(in_features, out_features) tem:

* Pesos: uma matriz de tamanho (out_features, in_features)

* Viéses: um vetor de tamanho (out_features,)

### Neste caso:

- Camada de entrada (0):

    in_features = 1 (uma feature de entrada)

    out_features = 2 (a primeira camada oculta tem 2 neurônios)

    Por isso, o peso tem shape (2,1) e o viés tem 2 valores, um para cada neurônio.

- Camada oculta (2):

    Recebe 2 entradas (da camada anterior) e tem 2 neurônios → pesos (2,2) e viés (2,).

    Camada de saída (4):

    Recebe 2 entradas (camada oculta) e produz 1 saída → peso (1,2) e viés (1,).

### Em resumo:
- Cada elemento do viés corresponde a um neurônio da camada.

- Cada linha da matriz de pesos corresponde a um neurônio da camada de saída dessa camada.

# 2. O que significam os valores de saída da rede?

Saída da rede para as primeiras épocas:
```  
Época 0: tensor([[0.0096]])
Época 1: tensor([[0.0297]])
Época 2: tensor([[0.0495]])
```  

Dados: input = 1.0, target = 1.0

### Explicação:

Feedforward:

- Entrada 1.0 passa pela camada 0 → camada 2 → camada 4.

- Cada camada aplica:
```  
y = activation(input @ weight.T + bias)
```  

- Como os pesos são pequenos e o viés inicial é negativo, a saída inicial da rede é muito pequena (~0.01 na primeira época).

# 3. O que significam os valores de perda da rede?

- A perda inicial é 0.9809, próxima de 1.0, porque o target é 1.0 e a saída da rede é 0.0096.

- Isso indica que a rede ainda não aprendeu nada — só começou o treinamento.

# 4. O que significam os valores dos gradientes?

- Os gradientes indicam a direção para aproximar a saída do target.

- Note que na primeira camada, os gradientes são muito pequenos ou zero porque a saída ainda está muito longe de impactar diretamente a perda (efeito do backpropagation).

- Evolução:

```  
Com cada época, a saída cresce: 0.0096 → 0.0297 → 0.0495

A perda diminui: 0.9809 → 0.9414 → 0.9035
```  


- Isso mostra que a rede está aprendendo, mas lentamente, porque os pesos iniciais são pequenos e a taxa de aprendizado é moderada (0.01).


# Referência  
"Neural Networks: Forward pass and Backpropagation", Ritwick Roy, 2022, Disponível em: https://towardsdatascience.com/neural-networks-forward-pass-and-backpropagation-be3b75a1cfcc/
