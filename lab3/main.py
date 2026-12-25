import argparse
import struct
from pathlib import Path
import numpy as np



def read_depth(path):
    with Path(path).open('rb') as f:
        header = f.read(16)
        if len(header) != 16:
            raise ValueError('Ожидался заголовок из двух double (16 байт)')
        hf, wf = struct.unpack('<dd', header)
        if not (hf.is_integer() and wf.is_integer() and 1 < hf <= 10000 and 1 < wf <= 10000):
            raise ValueError('Некорректные размеры карты')
        h, w = int(hf), int(wf)
        values = np.fromfile(f, dtype='<f8')
    if values.size != h * w:
        raise ValueError(f'Ожидалось {h*w} значений, получено {values.size}')
    return values.reshape(h, w)



def build_mesh(depth, z_scale=1.0):
    h, w = depth.shape
    good = np.isfinite(depth) & (depth != 0)
    if not np.any(good):
        raise ValueError('Карта не содержит ненулевых значений глубины')
    indexes = np.full((h, w), -1, dtype=np.int32)
    ys, xs = np.nonzero(good)
    indexes[ys, xs] = np.arange(len(xs), dtype=np.int32)



    baseline = float(np.min(depth[good]))
    vertices = np.column_stack((xs - (w - 1)/2, (h - 1)/2 - ys,
                                (depth[ys, xs] - baseline) * z_scale)).astype(np.float64)
    quads = []
    for y in range(h - 1):
        for x in range(w - 1):
            a, b = indexes[y, x], indexes[y, x+1]
            c, d = indexes[y+1, x+1], indexes[y+1, x]
            if min(a, b, c, d) >= 0:
                quads.append((int(a), int(d), int(c), int(b)))
    return vertices, np.asarray(quads, dtype=np.int32).reshape(-1, 4)



def vertex_normals(vertices, quads):
    normals = np.zeros_like(vertices)
    for a, b, c, d in quads:
        n = np.cross(vertices[b] - vertices[a], vertices[d] - vertices[a])
        normals[[a,b,c,d]] += n
    length = np.linalg.norm(normals, axis=1)
    normals /= np.maximum(length[:,None], 1e-12)
    return normals



def export_ply(path, vertices, quads):
    with Path(path).open('w', encoding='ascii', newline='\n') as f:
        f.write('ply\nformat ascii 1.0\ncomment Depth map lab 3 variant 3\n')
        f.write(f'element vertex {len(vertices)}\n')
        f.write('property float x\nproperty float y\nproperty float z\n')
        f.write(f'element face {len(quads)}\n')
        f.write('property list uchar int vertex_indices\nend_header\n')
        for x, y, z in vertices:
            f.write(f'{x:.8f} {y:.8f} {z:.8f}\n')
        for a, b, c, d in quads:
            f.write(f'4 {a} {b} {c} {d}\n')



def view_opengl(vertices, quads):
    import pygame
    from OpenGL.GL import (glEnable, glColorMaterial, glLightfv, glLightModeli, glClearColor, glMatrixMode,
        glLoadIdentity, glClear, glTranslatef, glRotatef, glBegin, glEnd, glColor3f, glNormal3fv, glVertex3fv,
        GL_DEPTH_TEST, GL_NORMALIZE, GL_LIGHTING, GL_LIGHT0, GL_COLOR_MATERIAL, GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE,
        GL_POSITION, GL_DIFFUSE, GL_AMBIENT, GL_LIGHT_MODEL_TWO_SIDE, GL_TRUE, GL_PROJECTION, GL_MODELVIEW,
        GL_COLOR_BUFFER_BIT, GL_DEPTH_BUFFER_BIT, GL_QUADS)
    from OpenGL.GLU import gluPerspective
    pygame.init()
    pygame.display.set_mode((1000, 750), pygame.DOUBLEBUF | pygame.OPENGL)
    pygame.display.set_caption('ЛР №3 — вариант 3 — освещённая карта глубины')
    glEnable(GL_DEPTH_TEST)
    glEnable(GL_NORMALIZE)
    glEnable(GL_LIGHTING)
    glEnable(GL_LIGHT0)
    glEnable(GL_COLOR_MATERIAL)
    glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)
    glLightfv(GL_LIGHT0, GL_POSITION, (0.35, 0.7, 1.0, 0.0))
    glLightfv(GL_LIGHT0, GL_DIFFUSE, (0.95, 0.95, 0.95, 1.0))
    glLightfv(GL_LIGHT0, GL_AMBIENT, (0.25, 0.25, 0.25, 1.0))
    glLightModeli(GL_LIGHT_MODEL_TWO_SIDE, GL_TRUE)
    glClearColor(.06, .07, .10, 1.0)
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    gluPerspective(45, 1000 / 750, .1, 3000)
    glMatrixMode(GL_MODELVIEW)
    center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
    span = np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0))
    distance = max(20.0, span * 1.65)
    normals = vertex_normals(vertices, quads)
    zmin, zmax = vertices[:,2].min(), vertices[:,2].max()
    colors = (vertices[:,2] - zmin) / max(zmax-zmin, 1e-12)
    pitch, yaw = 58., -30.
    clock = pygame.time.Clock()
    dragging = False
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1: dragging = True
                elif event.button == 4: distance *= .9
                elif event.button == 5: distance *= 1.1
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                dragging = False
            elif event.type == pygame.MOUSEMOTION and dragging:
                yaw += event.rel[0] * .45
                pitch += event.rel[1] * .45
            elif event.type == pygame.MOUSEWHEEL:
                distance *= .9 ** event.y
        keys = pygame.key.get_pressed()
        if keys[pygame.K_LEFT]: yaw -= 1.5
        if keys[pygame.K_RIGHT]: yaw += 1.5
        if keys[pygame.K_UP]: pitch -= 1.5
        if keys[pygame.K_DOWN]: pitch += 1.5
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glLoadIdentity()
        glTranslatef(0, 0, -distance)
        glRotatef(pitch, 1, 0, 0)
        glRotatef(yaw, 0, 0, 1)
        glTranslatef(*(-center))
        glBegin(GL_QUADS)
        for quad in quads:
            for idx in quad:
                idx = int(idx)
                t = float(colors[idx])
                glColor3f(.13 + .48*t, .35 + .47*t, .75 + .18*t)
                glNormal3fv(normals[idx].astype(np.float32))
                glVertex3fv(vertices[idx].astype(np.float32))
        glEnd()
        pygame.display.flip()
        clock.tick(60)
    pygame.quit()



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('file', nargs='?', default='DepthMap_3.dat')
    parser.add_argument('--no-view', action='store_true')
    parser.add_argument('--z-scale', type=float, default=1.0,
                        help='Масштаб перепадов высот; по умолчанию 1.0')
    args = parser.parse_args()
    if args.z_scale <= 0:
        parser.error('--z-scale должен быть положительным')

    depth = read_depth(args.file)
    vertices, quads = build_mesh(depth, args.z_scale)
    output = Path(args.file).with_suffix('.ply')
    export_ply(output, vertices, quads)
    valid = depth[np.isfinite(depth) & (depth != 0)]
    print('Размер:', depth.shape)
    print('Диапазон глубин:', float(valid.min()), float(valid.max()))
    print('Вершин:', len(vertices), 'Четырёхугольников:', len(quads))
    print('Масштаб высот:', args.z_scale)
    print('Экспорт:', output.resolve())
    if not args.no_view:
        view_opengl(vertices, quads)



if __name__ == '__main__':
    main()
