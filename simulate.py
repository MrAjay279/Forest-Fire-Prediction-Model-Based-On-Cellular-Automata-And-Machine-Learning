import pygame
import numpy as np
from PIL import Image
import tkinter as tk
from tkinter import filedialog

# Constants
WIDTH, HEIGHT = 1000, 600
CELL_SIZE = 10
PANEL_WIDTH = 400  # Increased from 350 to 400
ROWS, COLS = (WIDTH - PANEL_WIDTH) // CELL_SIZE, HEIGHT // CELL_SIZE  # ROWS = 60, COLS = 60
TREE = (34, 139, 34)
BURNING = (255, 102, 0)
ASH = (80, 80, 80)
WATER = (30, 144, 255)
BACKGROUND = (200, 200, 200)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
PANEL_COLOR = (40, 40, 40)
BUTTON_COLOR = (60, 120, 170)
BUTTON_HOVER_COLOR = (100, 160, 210)
EXIT_BUTTON_COLOR = (200, 50, 50)
EXIT_BUTTON_HOVER_COLOR = (240, 80, 80)
BORDER_COLOR = (150, 150, 150)
FPS = 10

class Button:
    def __init__(self, x, y, width, height, text, action, color=BUTTON_COLOR, hover_color=BUTTON_HOVER_COLOR):
        self.rect = pygame.Rect(x, y, width, height)
        self.color = color
        self.hover_color = hover_color
        self.text = text
        self.action = action
        self.font = pygame.font.Font(None, 32)
        self.is_hovered = False
    
    def draw(self, surface):
        current_color = self.hover_color if self.is_hovered else self.color
        pygame.draw.rect(surface, current_color, self.rect, border_radius=12)
        pygame.draw.rect(surface, WHITE, self.rect, 2, border_radius=12)
        text_surface = self.font.render(self.text, True, WHITE)
        text_rect = text_surface.get_rect(center=self.rect.center)
        surface.blit(text_surface, text_rect)
    
    def handle_event(self, event):
        if event.type == pygame.MOUSEMOTION:
            self.is_hovered = self.rect.collidepoint(event.pos)
        if event.type == pygame.MOUSEBUTTONDOWN and self.rect.collidepoint(event.pos):
            self.action()

class ForestGrid:
    def __init__(self, rows, cols, image_path=None):
        self.rows = rows
        self.cols = cols
        self.image_path = image_path
        self.grid = self.generate_forest_from_image()
    
    def generate_forest_from_image(self):
        if self.image_path is None:
            return [["T" for _ in range(self.rows)] for _ in range(self.cols)]
        try:
            image = Image.open(self.image_path).convert('L')
            image = image.resize((self.rows, self.cols))
            pixels = np.array(image)
            return [["T" if pixels[y, x] >= 100 else "W" for x in range(self.rows)] for y in range(self.cols)]
        except Exception as e:
            print(f"Error loading image: {e}")
            return [["T" for _ in range(self.rows)] for _ in range(self.cols)]
    
    def update_image(self, image_path):
        self.image_path = image_path
        self.grid = self.generate_forest_from_image()
    
    def get_state(self):
        return [row[:] for row in self.grid]
    
    def set_state(self, new_grid):
        self.grid = [row[:] for row in new_grid]
    
    def start_fire(self, x, y):
        if 0 <= y < self.cols and 0 <= x < self.rows and self.grid[y][x] == "T":
            self.grid[y][x] = "F"
            return "Fire Started!"
        return None

class FireSpreadModel:
    def __init__(self):
        self.wind_directions = ["None", "North", "West", "South", "East"]
        self.wind_index = 0
    
    def spread_fire(self, grid):
        new_grid = [row[:] for row in grid]
        wind_dy, wind_dx = {
            "None": (0, 0),
            "North": (-1, 0),
            "West": (0, -1),
            "South": (1, 0),
            "East": (0, 1)
        }[self.wind_directions[self.wind_index]]
        
        for y in range(len(grid)):
            for x in range(len(grid[0])):
                if grid[y][x] == "F":
                    new_grid[y][x] = "A"
                    if wind_dy == 0 and wind_dx == 0:
                        for dy, dx in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
                            ny, nx = y + dy, x + dx
                            if 0 <= ny < len(grid) and 0 <= nx < len(grid[0]) and grid[ny][nx] == "T":
                                new_grid[ny][nx] = "F"
                    else:
                        ny, nx = y + wind_dy, x + wind_dx
                        if 0 <= ny < len(grid) and 0 <= nx < len(grid[0]) and grid[ny][nx] == "T":
                            new_grid[ny][nx] = "F"
        return new_grid, "Fire Spread!"
    
    def change_wind(self):
        self.wind_index = (self.wind_index + 1) % len(self.wind_directions)
        return self.wind_directions[self.wind_index], f"Wind Changed to {self.wind_directions[self.wind_index]}!"

class SimulatorUI:
    def __init__(self, grid, model):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Forest Fire Spread Simulation")
        self.grid = grid
        self.model = model
        self.clock = pygame.time.Clock()
        self.status_message = None
        self.status_time = 0
        
        # Initialize tkinter for file dialog
        self.root = tk.Tk()
        self.root.withdraw()  # Hide the main tkinter window
        
        self.buttons = [
            Button(WIDTH - PANEL_WIDTH + 100, 120, 200, 50, "Upload Image", self.upload_image),
            Button(WIDTH - PANEL_WIDTH + 100, 190, 200, 50, "Start Fire", self.start_fire),
            Button(WIDTH - PANEL_WIDTH + 100, 260, 200, 50, "Spread Fire", self.spread_fire),
            Button(WIDTH - PANEL_WIDTH + 100, 330, 200, 50, "Reset", self.reset),
            Button(WIDTH - PANEL_WIDTH + 100, 400, 200, 50, "Change Wind", self.change_wind),
            Button(WIDTH - PANEL_WIDTH + 100, 470, 200, 50, "Exit", self.exit, color=EXIT_BUTTON_COLOR, hover_color=EXIT_BUTTON_HOVER_COLOR)
        ]
    
    def upload_image(self):
        file_path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp")]
        )
        if file_path:
            self.grid.update_image(file_path)
            self.status_message = "Image Uploaded!"
            self.status_time = pygame.time.get_ticks()
    
    def start_fire(self):
        message = self.grid.start_fire(self.grid.rows // 2, self.grid.cols // 2)
        if message:
            self.status_message = message
            self.status_time = pygame.time.get_ticks()
    
    def spread_fire(self):
        new_grid, message = self.model.spread_fire(self.grid.get_state())
        self.grid.set_state(new_grid)
        self.status_message = message
        self.status_time = pygame.time.get_ticks()
    
    def reset(self):
        self.grid.set_state(self.grid.generate_forest_from_image())
        self.status_message = "Grid Reset!"
        self.status_time = pygame.time.get_ticks()
    
    def change_wind(self):
        wind, message = self.model.change_wind()
        self.status_message = message
        self.status_time = pygame.time.get_ticks()
    
    def exit(self):
        pygame.quit()
        self.root.destroy()  # Clean up tkinter
        exit()
    
    def draw_grid(self):
        color_map = {"T": TREE, "F": BURNING, "A": ASH, "W": WATER}
        for y in range(self.grid.cols):
            for x in range(self.grid.rows):
                cell_color = color_map.get(self.grid.grid[y][x], BACKGROUND)
                if cell_color == TREE and (x + y) % 2 == 0:
                    cell_color = (30, 130, 30)
                pygame.draw.rect(self.screen, cell_color,
                               (x * CELL_SIZE, y * CELL_SIZE, CELL_SIZE, CELL_SIZE))
                pygame.draw.rect(self.screen, (180, 180, 180),
                               (x * CELL_SIZE, y * CELL_SIZE, CELL_SIZE, CELL_SIZE), 1)
    
    def draw_panel(self):
        pygame.draw.rect(self.screen, PANEL_COLOR, (WIDTH - PANEL_WIDTH, 0, PANEL_WIDTH, HEIGHT))
        pygame.draw.rect(self.screen, BORDER_COLOR, (WIDTH - PANEL_WIDTH, 0, PANEL_WIDTH, HEIGHT), 2)
        
        font = pygame.font.Font(None, 36)  # Reduced from 40 to 36
        title_text = font.render("Forest Fire Spread Simulator", True, WHITE)
        title_rect = title_text.get_rect(center=(WIDTH - PANEL_WIDTH // 2, 30))
        self.screen.blit(title_text, title_rect)
        
        wind_text = font.render(f"Wind: {self.model.wind_directions[self.model.wind_index]}", True, WHITE)
        wind_rect = wind_text.get_rect(center=(WIDTH - PANEL_WIDTH // 2, 80))
        self.screen.blit(wind_text, wind_rect)
        
        if self.status_message and pygame.time.get_ticks() - self.status_time < 2000:
            status_font = pygame.font.Font(None, 30)
            status_text = status_font.render(self.status_message, True, (255, 255, 0))
            status_rect = status_text.get_rect(center=(WIDTH - PANEL_WIDTH // 2, HEIGHT - 50))
            self.screen.blit(status_text, status_rect)
        
        for button in self.buttons:
            button.draw(self.screen)
    
    def run(self):
        running = True
        while running:
            self.screen.fill(BACKGROUND)
            self.draw_grid()
            self.draw_panel()
            
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    x, y = pygame.mouse.get_pos()
                    if x < WIDTH - PANEL_WIDTH:
                        message = self.grid.start_fire(x // CELL_SIZE, y // CELL_SIZE)
                        if message:
                            self.status_message = message
                            self.status_time = pygame.time.get_ticks()
                for button in self.buttons:
                    button.handle_event(event)
            
            pygame.display.flip()
            self.clock.tick(FPS)
        
        pygame.quit()
        self.root.destroy()

def main():
    grid = ForestGrid(ROWS, COLS)  # No initial image
    model = FireSpreadModel()
    ui = SimulatorUI(grid, model)
    ui.run()

if __name__ == "__main__":
    main()