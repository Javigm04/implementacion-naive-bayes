from sklearn.base import BaseEstimator
from sklearn.base import ClassifierMixin
from collections import Counter
import numpy as np
import random

class Node:
    def __init__(self):
        # Indica si el nodo es una hoja, o no
        self.is_leaf = False

        # Atributos relacionados con la variable que representa el nodo
        self.is_num = True        # Indica si la variable es numérica (True) o categórica (False)
        self.cat_dict = dict()    # Diccionario para variables categóricas con formato {valor: indice}
        
        # Atributos cuando el objeto es una raíz
        self.var = None         # Nombre de la variable de corte
        self.var_index = -1     # Índice de la variable de corte
        self.cut_value = 0      # Valor de la variable de corte, en caso de ser numérica
        self.children = []      # Lista de hijos

        # Atributos cuando el objeto es una hoja
        self.class_value = -1       # Valor de la clase si el nodo es hoja
        self.class_count = (0,0)    # Tupla con el formato (casos con valor class_value, casos totales en la hoja)

        # Profundidad del nodo
        self.depth = -1

    def __str__(self):
        output = ''
        if self.is_leaf:
            output += 'Class value: ' + str(self.class_value) + '\tCounts: ' + str(self.class_count)
        else:
            output += 'Feature '+ str(self.var)
            for i in range(len(self.children)):
                output += '\n'+'\t'*(self.depth+1)+str(self.cut_value)+': '+str(self.children[i]) 
            
        return output
    
    # Esta función nos servirá para hacer predicciones recursivamente hasta llegar a un nodo hoja. Debe ser completada
    def predict(self,x):
        if self.is_leaf:
            return self.class_value
        else:
            if self.is_num:
                if x[self.var_index] <= self.cut_value:
                    return self.children[0].predict(x)
                else:
                    return self.children[1].predict(x)
            else:
                i = self.cat_dict.get(x[self.var_index], None)
                return self.children[i].predict(x)


class C45Classifier(BaseEstimator, ClassifierMixin):

    # Constructor de la clase, aquí se definen e inicializan las variables de la clase.
    def __init__(self, vars, disc, cont, max_depth=2, criterion='classification_error', prune=False, alpha_prune=1.0):
        self.max_depth = max_depth
        self.criterion = criterion
        self.prune = prune

        self.vars = vars # nombres de las variables de X
        self.disc = disc # nombres de las variables de X discretas
        self.cont = cont # nombres de las variables de X continuas

        self.unique_values = dict() # indice_columna: np.array(valores únicos)
        self.class_values = None # valores de clase
        self.alpha_prune = alpha_prune

        self.n_nodes = 1
        self.pruned_nodes = 0

        # Diccionario que nos permitirá convertir el nombre de la variable en su índice.
        self.features_dict = {feat: i for i, feat in enumerate(self.vars)}

        # Raíz del árbol
        self.tree = Node()


    # Función para entrenar el modelo.
    def fit(self, X, y):
        # guardamos los valores únicos del entrenamiento
        for i in range(len(self.vars)):
            self.unique_values[i] = np.unique(X[:, i])
        self.class_values = np.unique(y)
        # Llamada a la función recursiva que aprende el árbol.
        self._partial_fit(X, y, self.tree, 0, set([]))

        if self.prune:
            self._prune_tree(self.tree)
        
        return self
    

    # Función para hacer predicciones.
    def predict(self, X):
        return np.array([self.tree.predict(x) for x in X])
    

    # Función recursiva que busca la variable y corte que maximiza la ganancia de información.
    # - Las variables continuas se tratan con un corte binario, lo que quiere decir que pueden ser usadas multiples veces. 
    # - Las variables discretas ramifican tantas veces como valores tengan, asi que solo pueden ser usadas una vez por camino, 
    #   debiendo almacenarlas en el conjunto `borradas`. 
    def _partial_fit(self, X, y, current_tree, current_depth, borradas):
        def _make_leaf():
            current_tree.is_leaf = True
            counts = Counter(y)
            max_value = counts.most_common(1) # most_common(1) devuelve una lista con el elemento más común y su frecuencia.
            current_tree.class_value = max_value[0][0]
            current_tree.class_count = (max_value[0][1], len(y))
            return

        if len(y) == 0:
            current_tree.is_leaf = True
            current_tree.class_value = self.class_values[random.randint(0,len(self.class_values)-1)]
            current_tree.class_count = (0, 0)
            return

        # Antes de nada, si hemos alcanzado la profundidad máxima, el nodo se convierte en hoja.
        if current_depth >= self.max_depth:
            _make_leaf()
            return

        # Primero obtenemos el mejor punto de corte para el nodo actual dependiendo del criterio.
        best_var, cut_value, is_num = self._split(X, y, borradas, self.criterion)

        # Si no hay ninguna partición que mejore la actual, el nodo se convierte en hoja.
        if best_var is None:
            _make_leaf()
            return
    
        # Antes de llamar a la función recursiva, hay que actualizar los valores del árbol.
        borradas_copy = borradas.copy()
        if not is_num:    # Solo borramos las variables categóricas ya que estarán totalmente particionadas.
            borradas_copy.add(best_var)
            current_tree.is_num = False

        _make_leaf() # para guardarnos los valores de clase que llegan a este nodo (necesario para poda)
        current_tree.is_leaf = False
        current_tree.depth = current_depth
        current_tree.var = best_var
        current_tree.var_index = self.features_dict[best_var]

        # Finalmente, se hace la llamada recursiva en función de si es numérica o categórica.
        if is_num:
            current_tree.cut_value = cut_value
            current_tree.children = [Node(), Node()]
            self.n_nodes += 2
            c = X[:, current_tree.var_index] <= cut_value
            self._partial_fit(X[c], y[c], current_tree.children[0], current_depth+1, borradas_copy)
            self._partial_fit(X[~c], y[~c], current_tree.children[1], current_depth+1, borradas_copy)
        else:
            t = X[:, current_tree.var_index]
            self.n_nodes += len(self.unique_values[self.features_dict[best_var]])
            for k in self.unique_values[self.features_dict[best_var]]:
                current_tree.children.append(Node())
                current_tree.cat_dict[k] = len(current_tree.children)-1
                c = t == k
                self._partial_fit(X[c], y[c], current_tree.children[-1], current_depth+1, borradas_copy)

        return


    # Cálculo del mejor punto de corte.
    def _split(self, X, y, borradas, criterion='classification_error'): # X: variables predictoras, y: variable de clase
        # Error actual (sin partición)
        error_best = round(self._compute_split_criterion(y, criterion), 5)
        best_var = None
        is_num = True
        cut_value = None    # Para variables categóricas no hay valor de corte (devolvemos None).

        for var in self.vars:
            index = self.features_dict[var]
            
            if var in self.disc:
                # calculamos el criterio seleccionado particionando en var, si mejora error_best (es menor),
                # particionamos, cambiando best_var a var, is_num a False y error_best al criterio calculado
                if var in borradas: # si está en borradas, al ser discreta, no la usamos
                    continue

                error = 0
                vr = X[:, index]
                tested = set() # me da mejores resultados que obtener los valores con np.unique
                for v in vr:
                    if v in tested:
                        continue
                    tested.add(v)
                    cond = vr == v
                    error += self._compute_split_criterion(y[cond], criterion)*cond.sum()/len(vr)

                if error < error_best:
                    error_best = error
                    best_var = var
                    is_num = False
            elif var in self.cont: # TODO: piensa más cosas para agilizar
                x = X[:, index]
                v = np.unique(x)

                if len(v) > 50: # si hay más de 10 valores únicos, probamos los deciles
                    v = np.percentile(x, np.arange(10, 100, 10))

                for i in v:
                    cond = x <= i # valores menores o iguales al punto de corte
                    csum = cond.sum() # cantidad de menores o iguales al punto de corte
                    error = self._compute_split_criterion(y[cond], criterion) * csum
                    error += self._compute_split_criterion(y[~cond], criterion) * (len(y) - csum)
                    error /= len(y)

                    if error < error_best:
                        error_best = error
                        best_var = var
                        is_num = True
                        cut_value = i

            # Si conseguimos un error de 0 (óptimo), terminamos
            if error_best == 0:
                break

        return best_var, cut_value, is_num


    def _compute_split_criterion(self, y, criterion='classification_error'):
        v, c = np.unique(y, return_counts=True)
        p = c / len(y)

        if criterion == 'classification_error':
            return 0 if len(y) == 0 else 1 - (np.max(c)/len(y))
        elif criterion == 'entropy':
            return -np.sum(p*np.log2(p))
        elif criterion == 'gini':
            return 1 - np.sum(np.power(p, 2))
        else:
            raise ValueError('Criterio no válido.')

    
    def _prune_tree(self, node):
        # si el nodo es hoja, no hay nada que podar
        if node.is_leaf:
            return

        # aplicamos el proceso de poda a cada hijo
        error_pre = 0
        leaves = True
        for c in node.children:
            self._prune_tree(c)
            leaves = leaves and c.is_leaf
            # en este punto sería hoja, guardamos su error esperado
            error = (c.class_count[1] - c.class_count[0] + len(self.class_values) - 1) / (c.class_count[1] + len(self
                                                                                                           .class_values))
            error_pre += round(error*c.class_count[1]/node.class_count[1], 5)

        # si algún hijo no ha podido podarse, el subárbol actual no va a poder podarse
        if not leaves:
            return
        # en este punto todos los hijos son hoja y tenemos el error cometido en el subárbol, tratamos
        # de podar
        error_pod = (node.class_count[1] - node.class_count[0] + len(self.class_values) - 1) / (node.class_count[1] + len(self.class_values))
        if self.alpha_prune*error_pod <= error_pre:
            node.is_leaf = True
            self.pruned_nodes += len(node.children)
            node.children = []

    # Función para imprimir el modelo.
    def __str__(self):
        return str(self.tree)
    