import random
import time
import numpy as np

# --- CONSTANTES ---
NUM_CELDAS = 20
BATERIA_MAX = 21 
ESTADOS_CELDA = {'LIMPIA': 0, 'SUCIA': 1, 'MUY_SUCIA': 2, 'OBSTACULO': 3}
ACCIONES = {0: 'IZQUIERDA', 1: 'DERECHA', 2: 'LIMPIAR', 3: 'ALEATORIO'}

class EntornoAspiradora:
    def __init__(self, num_sucias=5, num_obstaculos=0):
        self.mapa_base = [ESTADOS_CELDA['LIMPIA']] * NUM_CELDAS
        
        pos_disponibles = list(range(NUM_CELDAS))
        random.shuffle(pos_disponibles)
        
        for _ in range(num_obstaculos):
            if pos_disponibles: self.mapa_base[pos_disponibles.pop()] = ESTADOS_CELDA['OBSTACULO']
                
        for _ in range(num_sucias):
            if pos_disponibles: 
                self.mapa_base[pos_disponibles.pop()] = random.choice([ESTADOS_CELDA['SUCIA'], ESTADOS_CELDA['MUY_SUCIA']])

        pos_inicios = [i for i in range(NUM_CELDAS) if self.mapa_base[i] != ESTADOS_CELDA['OBSTACULO']]
        self.posicion_inicial = random.choice(pos_inicios)
        
        self.reiniciar()

    def reiniciar(self):
        self.celdas = list(self.mapa_base)
        self.bateria = BATERIA_MAX
        self.celdas_limpiadas = 0
        self.movimientos = 0
        self.recargas = 0
        self.posicion = self.posicion_inicial
        self.vivo = True
        self.estado_cerebro = 0 
        
        # NUEVO: Calculamos la meta real al iniciar el mapa
        self.meta_limpiezas = self.contar_sucias_alcanzables() 

    # NUEVO MÉTODO (Añádelo dentro de la clase EntornoAspiradora)
    def contar_sucias_alcanzables(self):
        alcanzables = 0
        # Escanear hacia la izquierda (incluyendo la casilla de inicio)
        for i in range(self.posicion_inicial, -1, -1):
            if self.celdas[i] == ESTADOS_CELDA['OBSTACULO']: break
            if self.celdas[i] in [ESTADOS_CELDA['SUCIA'], ESTADOS_CELDA['MUY_SUCIA']]:
                alcanzables += 1
                
        # Escanear hacia la derecha
        for i in range(self.posicion_inicial + 1, NUM_CELDAS):
            if self.celdas[i] == ESTADOS_CELDA['OBSTACULO']: break
            if self.celdas[i] in [ESTADOS_CELDA['SUCIA'], ESTADOS_CELDA['MUY_SUCIA']]:
                alcanzables += 1
                
        return alcanzables 

    def obtener_situacion(self):
        actual = self.celdas[self.posicion]
        izq = self.celdas[self.posicion - 1] if self.posicion > 0 else ESTADOS_CELDA['OBSTACULO']
        der = self.celdas[self.posicion + 1] if self.posicion < NUM_CELDAS - 1 else ESTADOS_CELDA['OBSTACULO']
        
        estado_visual = (actual * 16) + (izq * 4) + der
        # Desplaza el índice a la segunda mitad del genoma si estado_cerebro es 1
        return estado_visual + (self.estado_cerebro * 64)

    def ejecutar_accion(self, accion_idx):
        if not self.vivo: return 0, "MUERTO"
        
        recompensa = 0 
        accion_gen = ACCIONES[accion_idx]
        accion_ejecutada = accion_gen
        
        if accion_gen == 'ALEATORIO':
            # Nota que aquí ya deberías quitar 'CARGAR' de las opciones aleatorias
            accion_ejecutada = random.choice(['IZQUIERDA', 'DERECHA', 'LIMPIAR'])

        # 1. Restamos la batería por existir/moverse
        self.bateria -= 1 

        # 2. Ejecutamos la acción (solo Izquierda, Derecha o Limpiar)
        if accion_ejecutada == 'IZQUIERDA':
            if self.posicion > 0 and self.celdas[self.posicion - 1] != ESTADOS_CELDA['OBSTACULO']:
                self.posicion -= 1
                self.movimientos += 1
            else:
                recompensa -= 5 # Chocar
                
        elif accion_ejecutada == 'DERECHA':
            if self.posicion < NUM_CELDAS - 1 and self.celdas[self.posicion + 1] != ESTADOS_CELDA['OBSTACULO']:
                self.posicion += 1
                self.movimientos += 1
            else:
                recompensa -= 5 # Chocar
                
        elif accion_ejecutada == 'LIMPIAR':
            if self.celdas[self.posicion] == ESTADOS_CELDA['MUY_SUCIA']:
                self.celdas[self.posicion] = ESTADOS_CELDA['SUCIA']
                recompensa += 20 
            elif self.celdas[self.posicion] == ESTADOS_CELDA['SUCIA']:
                self.celdas[self.posicion] = ESTADOS_CELDA['LIMPIA']
                self.celdas_limpiadas += 1
                recompensa += 20 
            else:
                recompensa -= 3 # Castigo por limpiar donde ya está limpio

        # 3. EL MECANISMO AUTOMÁTICO (Sin premios ni castigos)
        if self.bateria <= 0:
            self.bateria = BATERIA_MAX
            self.posicion = self.posicion_inicial
            self.recargas += 1
            self.estado_cerebro = 1 - self.estado_cerebro 
            
        return recompensa, accion_ejecutada
class AlgoritmoGenetico:
    def __init__(self, num_obstaculos, tamano_poblacion=200, tasa_mutacion=0.1):
        self.num_obstaculos = num_obstaculos 
        self.tamano_poblacion = tamano_poblacion
        self.tasa_mutacion = tasa_mutacion
        # Genoma ampliado a 128 para acomodar las dos fases de comportamiento
        self.longitud_cromosoma = 128 
        self.poblacion = [[random.choice(list(ACCIONES.keys())) for _ in range(self.longitud_cromosoma)] for _ in range(tamano_poblacion)]
        self.mapas_entrenamiento = []

    def generar_nuevos_mapas(self):
        self.mapas_entrenamiento = [EntornoAspiradora(num_sucias=5, num_obstaculos=self.num_obstaculos) for _ in range(5)]

    def evaluar_fitness(self, individuo):
        puntaje_total = 0
        for mapa in self.mapas_entrenamiento:
            mapa.reiniciar()
            # Mantenemos los 128 pasos límite para exigir eficiencia
            for _ in range(128): 
                if mapa.celdas_limpiadas == 5: 
                    puntaje_total += 300 
                    break
                situacion = mapa.obtener_situacion()
                recompensa, _ = mapa.ejecutar_accion(individuo[situacion])
                puntaje_total += recompensa
                
            # --- NUEVO CASTIGO: Multa por holgazanería ---
            # Se aplica justo al terminar la simulación de este mapa
            sucias = mapa.celdas.count(ESTADOS_CELDA['SUCIA'])
            muy_sucias = mapa.celdas.count(ESTADOS_CELDA['MUY_SUCIA'])
            celdas_sin_limpiar = sucias + muy_sucias
            
            puntaje_total -= (celdas_sin_limpiar * 100)

        return puntaje_total / 5
        
    def cruzar(self, p1, p2):
        corte = random.randint(1, self.longitud_cromosoma - 1)
        return p1[:corte] + p2[corte:], p2[:corte] + p1[corte:]
        
    def mutar(self, ind):
        return [random.choice(list(ACCIONES.keys())) if random.random() < self.tasa_mutacion else gen for gen in ind]
    def evolucionar(self, generaciones=500):
        mejor_cromosoma_global = None
        mejor_fitness_historico = -float('inf')
        self.generar_nuevos_mapas() 

        for gen in range(generaciones + 1):
            self.generar_nuevos_mapas()
            if mejor_cromosoma_global is not None:
                mejor_fitness_historico = self.evaluar_fitness(mejor_cromosoma_global)

            fitness_poblacion = [self.evaluar_fitness(ind) for ind in self.poblacion]
            mejor_idx = int(np.argmax(fitness_poblacion))
            
            if fitness_poblacion[mejor_idx] > mejor_fitness_historico:
                mejor_fitness_historico = fitness_poblacion[mejor_idx]
                mejor_cromosoma_global = list(self.poblacion[mejor_idx])
            
            if gen % 100 == 0:
                print(f"  -> Entrenamiento Gen {gen:03d} completado | Record Fitness: {mejor_fitness_historico:.2f}")
            
            nueva_poblacion = [mejor_cromosoma_global] 
            while len(nueva_poblacion) < self.tamano_poblacion:
                torneo1 = random.sample(list(enumerate(fitness_poblacion)), 3)
                p1 = self.poblacion[max(torneo1, key=lambda x: x[1])[0]]
                torneo2 = random.sample(list(enumerate(fitness_poblacion)), 3)
                p2 = self.poblacion[max(torneo2, key=lambda x: x[1])[0]]
                
                h1, h2 = self.cruzar(p1, p2)
                nueva_poblacion.extend([self.mutar(h1), self.mutar(h2)])
                
            self.poblacion = nueva_poblacion[:self.tamano_poblacion]
            
        return mejor_cromosoma_global
    

def evaluacion_y_simulaciones_finales(mejor_individuo, num_obstaculos):
    total_movimientos = 0
    total_limpiezas = 0
    total_recargas = 0
    
    print(f"\n--- INICIANDO 100 SIMULACIONES DE PRÁCTICA ({num_obstaculos} Obstáculos) ---")
    
    for sim in range(100): 
        entorno = EntornoAspiradora(num_sucias=5, num_obstaculos=num_obstaculos)
        
        # --- CAMBIO 1: Ver las primeras 10 simulaciones ---
        mostrar_visual = (sim < 10) 
        
        if mostrar_visual:
            print(f"\n>> Demostración Visual de la Simulación {sim + 1}/100 <<")
            simbolos = {0: '·', 1: 's', 2: 'S', 3: 'X'} 

        paso = 0
        while entorno.celdas_limpiadas < 5 and paso < 128: 
            situacion = entorno.obtener_situacion()
            accion_idx = mejor_individuo[situacion]
            
            if mostrar_visual:
                mundo_str = ""
                for i in range(NUM_CELDAS):
                    if i == entorno.posicion:
                        mundo_str += f"[R{entorno.estado_cerebro}]"
                    else:
                        mundo_str += f" {simbolos[entorno.celdas[i]]} "
                        
                nombre_gen = ACCIONES[accion_idx]
                _, accion_real = entorno.ejecutar_accion(accion_idx)
                texto = f"ALEATORIO -> {accion_real}" if nombre_gen == 'ALEATORIO' else accion_real
                
                print(f"Paso {paso+1:02d} | Bat: {entorno.bateria:02d} | Mundo: {mundo_str} | Decisión: {texto}")
                time.sleep(0.15)
            else:
                entorno.ejecutar_accion(accion_idx)
                
            # --- CAMBIO 2: Evitar el spam de "MUERTO" ---
            if not entorno.vivo:
                if mostrar_visual:
                    print("   [!] FATAL: El robot se quedó sin batería y ha muerto.")
                break # Rompe el ciclo while, terminando este mapa
                
            paso += 1
            
        if mostrar_visual:
            if mostrar_visual:
            # ACTUALIZAR PRINT DE FIN DE DEMOSTRACIÓN
                    print(f">> Fin de la Demostración {sim + 1}. Limpió: {entorno.celdas_limpiadas}/{entorno.meta_limpiezas} celdas alcanzables <<\n")

        total_movimientos += entorno.movimientos
        total_limpiezas += entorno.celdas_limpiadas
        total_recargas += entorno.recargas

    prom_mov = total_movimientos / 100
    prom_limp = total_limpiezas / 100
    prom_rec = total_recargas / 100
    cargas_totales = prom_rec if prom_rec > 0 else 1
    eficiencia = (prom_limp + prom_mov) / cargas_totales

    print(f"==================================================")
    print(f"RESULTADOS FINALES DE LAS 100 SIMULACIONES")
    print(f"==================================================")
    print(f"  -> Promedio Movimientos: {prom_mov:.2f} (Max 128)")
    print(f"  -> Promedio Celdas Limpiadas: {prom_limp:.2f} / 5")
    print(f"  -> Promedio Celdas Limpiadas: {prom_limp:.2f} (Meta variable por mapa)")
    print(f"  -> Promedio Recargas: {prom_rec:.2f}")
    print(f"  -> Eficiencia Energética: {eficiencia:.2f}\n")
if __name__ == "__main__":
    for obstaculos in [0, 1, 2]:
        print("*"*60)
        print(f"ENTRENANDO ROBOT DE DOS FASES ({obstaculos} Obstáculos)")
        print("*"*60)
        
        ga = AlgoritmoGenetico(num_obstaculos=obstaculos, tamano_poblacion=300)
        cerebro_campeon = ga.evolucionar(generaciones=1500)
        
        evaluacion_y_simulaciones_finales(cerebro_campeon, num_obstaculos=obstaculos)