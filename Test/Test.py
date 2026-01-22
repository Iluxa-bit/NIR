import heapq
import matplotlib.pyplot as plt
import matplotlib.patches as patches

class PathFinder:
    def __init__(self, grid_size=10):
        self.grid_size = grid_size
        self.grid = [[0 for _ in range(grid_size)] for _ in range(grid_size)]
        self.obstacles = []
        
    def clear_grid(self):
        """Очистить поле"""
        self.grid = [[0 for _ in range(self.grid_size)] for _ in range(self.grid_size)]
        self.obstacles = []
    
    def add_obstacle(self, x, y, width=1, height=1):
        """Добавить препятствие"""
        for i in range(x, min(x + width, self.grid_size)):
            for j in range(y, min(y + height, self.grid_size)):
                if 0 <= i < self.grid_size and 0 <= j < self.grid_size:
                    self.grid[i][j] = 1
                    self.obstacles.append((i, j))
    
    def get_user_input(self):
        """Получить данные от пользователя"""
        print(f"\n{'='*50}")
        print("НАСТРОЙКА КАРТЫ")
        print(f"Размер поля: {self.grid_size}x{self.grid_size}")
        print(f"{'='*50}")
        
        # Очищаем поле
        self.clear_grid()
        
        # Добавляем препятствия
        print("\nДобавьте препятствия (для завершения введите 'готово'):")
        while True:
            try:
                coords = input("Введите координаты препятствия (x y) или 'готово': ")
                if coords.lower() == 'готово':
                    break
                
                x, y = map(int, coords.split())
                if 0 <= x < self.grid_size and 0 <= y < self.grid_size:
                    self.add_obstacle(x, y)
                    print(f"Добавлено препятствие в ({x}, {y})")
                else:
                    print("Координаты вне диапазона!")
            except:
                print("Некорректный ввод. Используйте формат: '3 5'")
        
        # Запрашиваем старт и финиш
        print(f"\n{'='*50}")
        print("УКАЖИТЕ НАЧАЛО И КОНЕЦ МАРШРУТА")
        
        start = None
        goal = None
        
        while start is None:
            try:
                coords = input("Стартовая точка (x y): ")
                x, y = map(int, coords.split())
                if 0 <= x < self.grid_size and 0 <= y < self.grid_size and self.grid[x][y] == 0:
                    start = (x, y)
                else:
                    print("Недопустимая точка!")
            except:
                print("Некорректный ввод!")
        
        while goal is None:
            try:
                coords = input("Конечная точка (x y): ")
                x, y = map(int, coords.split())
                if 0 <= x < self.grid_size and 0 <= y < self.grid_size and self.grid[x][y] == 0:
                    goal = (x, y)
                else:
                    print("Недопустимая точка!")
            except:
                print("Некорректный ввод!")
        
        return start, goal
    
    def classic_a_star(self, start, goal):
        """Классический алгоритм A* (только кратчайший путь)"""
        open_set = []
        heapq.heappush(open_set, (0, start))
        
        came_from = {}
        g_score = {start: 0}
        f_score = {start: self.heuristic(start, goal)}
        
        while open_set:
            current = heapq.heappop(open_set)[1]
            
            if current == goal:
                return self.reconstruct_path(came_from, current)
            
            for neighbor in self.get_simple_neighbors(current):
                tentative_g = g_score[current] + 1
                
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score[neighbor] = tentative_g + self.heuristic(neighbor, goal)
                    heapq.heappush(open_set, (f_score[neighbor], neighbor))
        
        return None
    
    def smooth_a_star(self, start, goal):
        """A* с учетом плавности поворотов"""
        open_set = []
        heapq.heappush(open_set, (0, start))
        
        came_from = {}
        g_score = {start: 0}
        f_score = {start: self.heuristic(start, goal)}
        
        while open_set:
            current = heapq.heappop(open_set)[1]
            
            if current == goal:
                return self.reconstruct_path(came_from, current)
            
            parent = came_from.get(current)
            for neighbor, turn_cost in self.get_smart_neighbors(current, parent):
                tentative_g = g_score[current] + 1 + turn_cost
                
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score[neighbor] = tentative_g + self.heuristic(neighbor, goal)
                    heapq.heappush(open_set, (f_score[neighbor], neighbor))
        
        return None
    
    def heuristic(self, a, b):
        """Эвристическая функция (расстояние)"""
        return abs(a[0] - b[0]) + abs(a[1] - b[1])  # Манхэттенское расстояние
    
    def get_simple_neighbors(self, node):
        """Соседи для классического A* (4 направления)"""
        directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]
        neighbors = []
        
        for dx, dy in directions:
            x, y = node[0] + dx, node[1] + dy
            if 0 <= x < self.grid_size and 0 <= y < self.grid_size and self.grid[x][y] == 0:
                neighbors.append((x, y))
        
        return neighbors
    
    def get_smart_neighbors(self, node, parent=None):
        """Соседи для плавного A* (8 направлений + штраф за повороты)"""
        directions = [
            (0, 1), (1, 0), (0, -1), (-1, 0),     # прямо
            (1, 1), (1, -1), (-1, 1), (-1, -1)    # диагональ
        ]
        
        neighbors = []
        for dx, dy in directions:
            x, y = node[0] + dx, node[1] + dy
            
            if 0 <= x < self.grid_size and 0 <= y < self.grid_size and self.grid[x][y] == 0:
                # Штраф за резкие повороты
                turn_cost = 0
                if parent:
                    # Направление от родителя к текущей точке
                    prev_dx = node[0] - parent[0]
                    prev_dy = node[1] - parent[1]
                    
                    # Если направление изменилось - добавляем штраф
                    if (dx, dy) != (prev_dx, prev_dy):
                        # Больший штраф для прямых углов (90°)
                        if prev_dx * dx + prev_dy * dy == 0:  # Скалярное произведение = 0 → 90°
                            turn_cost = 10
                        else:
                            turn_cost = 5
                
                neighbors.append(((x, y), turn_cost))
        
        return neighbors
    
    def reconstruct_path(self, came_from, current):
        """Восстановить путь"""
        path = []
        while current in came_from:
            path.append(current)
            current = came_from[current]
        path.append(current)
        return path[::-1]
    
    def calculate_path_stats(self, path):
        """Рассчитать статистику пути"""
        if not path:
            return None
        
        stats = {
            'length': len(path),
            'turns': 0,
            'sharp_turns': 0
        }
        
        # Считаем повороты
        for i in range(2, len(path)):
            dx1 = path[i][0] - path[i-1][0]
            dy1 = path[i][1] - path[i-1][1]
            dx2 = path[i-1][0] - path[i-2][0]
            dy2 = path[i-1][1] - path[i-2][1]
            
            if (dx1, dy1) != (dx2, dy2):
                stats['turns'] += 1
                # Резкий поворот (90 градусов)
                if dx1 * dx2 + dy1 * dy2 == 0:
                    stats['sharp_turns'] += 1
        
        return stats
    
    def visualize_comparison(self, start, goal, path_classic, path_smooth):
        """Визуализировать сравнение двух алгоритмов"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Статистика
        stats_classic = self.calculate_path_stats(path_classic)
        stats_smooth = self.calculate_path_stats(path_smooth)
        
        # График 1: Классический A*
        self._plot_path(ax1, path_classic, start, goal, 
                       f"Классический A*\nДлина: {stats_classic['length']}\n"
                       f"Повороты: {stats_classic['turns']} (резких: {stats_classic['sharp_turns']})")
        
        # График 2: Плавный A*
        self._plot_path(ax2, path_smooth, start, goal,
                       f"Плавный A*\nДлина: {stats_smooth['length']}\n"
                       f"Повороты: {stats_smooth['turns']} (резких: {stats_smooth['sharp_turns']})")
        
        plt.tight_layout()
        plt.show()
        
        # Вывод сравнения в консоль
        print(f"\n{'='*60}")
        print("СРАВНЕНИЕ АЛГОРИТМОВ:")
        print(f"{'='*60}")
        print(f"{'Параметр':<20} {'Классический A*':<20} {'Плавный A*':<20}")
        print(f"{'-'*60}")
        print(f"{'Длина пути':<20} {stats_classic['length']:<20} {stats_smooth['length']:<20}")
        print(f"{'Всего поворотов':<20} {stats_classic['turns']:<20} {stats_smooth['turns']:<20}")
        print(f"{'Резких поворотов':<20} {stats_classic['sharp_turns']:<20} {stats_smooth['sharp_turns']:<20}")
        
        if stats_smooth['turns'] < stats_classic['turns']:
            print(f"\n✓ Наш алгоритм сократил количество поворотов на "
                  f"{stats_classic['turns'] - stats_smooth['turns']}!")
        else:
            print(f"\n⚠ Наш алгоритм сделал путь плавнее, но добавил поворотов.")
    
    def _plot_path(self, ax, path, start, goal, title):
        """Отрисовать один путь"""
        # Рисуем сетку
        for i in range(self.grid_size + 1):
            ax.plot([0, self.grid_size], [i, i], 'k', alpha=0.2)
            ax.plot([i, i], [0, self.grid_size], 'k', alpha=0.2)
        
        # Рисуем препятствия
        for x, y in self.obstacles:
            rect = patches.Rectangle((y-0.5, x-0.5), 1, 1, 
                                   facecolor='red', alpha=0.5)
            ax.add_patch(rect)
        
        # Рисуем путь
        if path:
            path_y = [p[0] + 0.5 for p in path]
            path_x = [p[1] + 0.5 for p in path]
            ax.plot(path_x, path_y, 'b-', linewidth=3, alpha=0.7, label='Путь')
            ax.scatter(path_x, path_y, c='blue', s=50, alpha=0.5)
        
        # Старт и финиш
        ax.scatter([start[1] + 0.5], [start[0] + 0.5], 
                  c='green', s=200, marker='o', label='Старт')
        ax.scatter([goal[1] + 0.5], [goal[0] + 0.5], 
                  c='yellow', s=200, marker='s', label='Финиш')
        
        # Настройки графика
        ax.set_xlim(-0.5, self.grid_size - 0.5)
        ax.set_ylim(-0.5, self.grid_size - 0.5)
        ax.set_aspect('equal')
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.invert_yaxis()  # Чтобы координаты соответствовали матрице

def main():
    """Основная функция программы"""
    print("="*60)
    print("СРАВНЕНИЕ АЛГОРИТМОВ ПОИСКА ПУТИ")
    print("="*60)
    print("1. Классический A* - ищет кратчайший путь")
    print("2. Наш алгоритм   - ищет путь с минимальными поворотами")
    print("="*60)
    
    # Создаем планировщик
    planner = PathFinder(grid_size=15)  # Поле 15x15
    
    # Получаем данные от пользователя
    start, goal = planner.get_user_input()
    
    # Ищем пути
    print("\n" + "="*50)
    print("ПОИСК ПУТЕЙ...")
    
    path_classic = planner.classic_a_star(start, goal)
    path_smooth = planner.smooth_a_star(start, goal)
    
    if path_classic and path_smooth:
        # Визуализируем сравнение
        planner.visualize_comparison(start, goal, path_classic, path_smooth)
        
        print("\n" + "="*50)
        print("КРАТКИЙ ВЫВОД:")
        print("="*50)
        print(" Классический A*: всегда найдет самый короткий путь")
        print(" Наш алгоритм: найдет более плавный путь (меньше резких поворотов)")
        print(" Идеально для: беспилотников, роботов, комфортной навигации")
    else:
        print(" Не удалось найти путь! Проверьте препятствия.")

if __name__ == "__main__":
    main()
