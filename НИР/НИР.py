import heapq
import matplotlib.pyplot as plt
import numpy as np

class SmoothAStar:
    """
    Модификация A* с учетом плавности пути
    """
    def __init__(self, grid):
        self.grid = grid  # 0 - свободно, 1 - препятствие
        self.rows = len(grid)
        self.cols = len(grid[0])
    
    def heuristic(self, a, b):
        # Евклидово расстояние
        return np.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)
    
    def get_neighbors(self, node, parent=None):
        """Получить соседей с учетом направления движения"""
        directions = [
            (0, 1), (1, 0), (0, -1), (-1, 0),  # прямые
            (1, 1), (1, -1), (-1, 1), (-1, -1) # диагональ
        ]
        
        neighbors = []
        for dx, dy in directions:
            x, y = node[0] + dx, node[1] + dy
            
            if 0 <= x < self.rows and 0 <= y < self.cols:
                if self.grid[x][y] == 0:  # свободно
                    # Штраф за резкие повороты
                    turn_cost = 0
                    if parent:
                        # Определяем изменение направления
                        prev_dx = node[0] - parent[0]
                        prev_dy = node[1] - parent[1]
                        
                        # Если направление изменилось - добавляем штраф
                        if (dx, dy) != (prev_dx, prev_dy):
                            turn_cost = 5  # штраф за поворот
                    
                    neighbors.append(((x, y), turn_cost))
        
        return neighbors
    
    def find_path(self, start, goal):
        """Поиск пути с учетом плавности"""
        open_set = []
        heapq.heappush(open_set, (0, start))
        
        came_from = {}
        g_score = {start: 0}
        f_score = {start: self.heuristic(start, goal)}
        
        while open_set:
            current = heapq.heappop(open_set)[1]
            
            if current == goal:
                # Восстановление пути
                path = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]
                path.append(start)
                return path[::-1]
            
            parent = came_from.get(current)
            for neighbor, turn_cost in self.get_neighbors(current, parent):
                tentative_g = g_score[current] + 1 + turn_cost
                
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score[neighbor] = tentative_g + self.heuristic(neighbor, goal)
                    heapq.heappush(open_set, (f_score[neighbor], neighbor))
        
        return None

# Пример использования
def create_grid():
    """Создание тестовой карты с препятствиями"""
    grid = np.zeros((20, 20))
    
    # Добавляем препятствия
    grid[5:15, 8:10] = 1
    grid[10:12, 3:18] = 1
    
    return grid

def visualize(grid, path, title="Путь A* с учетом плавности"):
    """Визуализация карты и пути"""
    plt.figure(figsize=(10, 8))
    
    # Отображаем сетку
    plt.imshow(grid, cmap='Greys', alpha=0.3)
    
    if path:
        # Отображаем путь
        path_x = [p[1] for p in path]
        path_y = [p[0] for p in path]
        plt.plot(path_x, path_y, 'b-', linewidth=2, label='Путь')
        plt.scatter(path_x, path_y, c='red', s=50, zorder=5)
    
    plt.title(title)
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.show()

# Основная программа
if __name__ == "__main__":
    # Создаем карту
    grid = create_grid()
    
    # Определяем старт и цель
    start = (0, 0)
    goal = (19, 19)
    
    # Ищем путь
    astar = SmoothAStar(grid)
    path = astar.find_path(start, goal)
    
    if path:
        print(f"Найден путь длиной {len(path)} шагов")
        print(f"Координаты пути: {path[:5]}...")  # Показываем первые 5 точек
        
        # Визуализируем
        visualize(grid, path)
        
        # Сравнение с обычным A* (можно добавить)
        # Здесь можно добавить сравнение с стандартным A*
    else:
        print("Путь не найден!")
