// Copyright 2025 DeepMind Technologies Limited
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// This file is DeepMind's official MuJoCo WebAssembly demo application
// (mujoco/wasm/demo_app/app.ts), transcribed from TypeScript to JavaScript
// with its logic unchanged. The only additions are marked "[scene glue]":
// a scene picker for this project's robot models, keyframe-aware reset,
// and start-paused so the uncontrolled robots are inspectable before
// physics runs. Rendering goes through MuJoCo's own visualization
// pipeline (mjv_updateScene -> MjvScene geoms), physics through mj_step.

import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

let mujoco;

// Backport of CapsuleGeometry class introduced in THREE.js r139
class CapsuleGeometry extends THREE.BufferGeometry {
  constructor(radius = 1, length = 1, capSegments = 4, radialSegments = 8) {
    const path = new THREE.Path();
    path.absarc(0, -length / 2, radius, Math.PI * 1.5, 0, false);
    path.absarc(0, length / 2, radius, 0, Math.PI * 0.5, false);
    const latheGeometry =
        new THREE.LatheGeometry(path.getPoints(capSegments), radialSegments);

    super();
    this.setIndex(latheGeometry.getIndex());
    this.setAttribute('position', latheGeometry.getAttribute('position'));
    this.setAttribute('normal', latheGeometry.getAttribute('normal'));
    this.setAttribute('uv', latheGeometry.getAttribute('uv'));

    this.type = 'CapsuleGeometry';
    this.parameters = { radius, length, capSegments, radialSegments };
  }
}

class App {
  constructor() {
    this.mjModel = null;
    this.mjData = null;
    this.paused = true;              // [scene glue] start paused
    this.frameId = null;
    this.maxGeoms = 2 ** 15;
    this.meshes = [];
    this.bufferGeometryCache = new Map();

    this.mjvPerturb = new mujoco.MjvPerturb();
    this.mjvOption = new mujoco.MjvOption();
    this.mjvCamera = new mujoco.MjvCamera();

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x26313d);

    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setSize(window.innerWidth, window.innerHeight);
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    document.body.appendChild(this.renderer.domElement);

    this.camera = new THREE.PerspectiveCamera(
        45, window.innerWidth / window.innerHeight, .1, 1000);
    this.camera.up.set(0, 0, 1);  // Mujoco uses z-up
    this.camera.position.set(2.0, 1.1, 1.15);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(0, 0, 0.7);

    window.addEventListener('resize', () => {
      this.camera.aspect = window.innerWidth / window.innerHeight;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(window.innerWidth, window.innerHeight);
    });
  }

  dispose() {
    if (this.mjvScene) this.mjvScene.delete();
    if (this.mjvCamera) this.mjvCamera.delete();
    if (this.mjvPerturb) this.mjvPerturb.delete();
    if (this.mjvOption) this.mjvOption.delete();
    if (this.mjData) this.mjData.delete();
    if (this.mjModel) this.mjModel.delete();

    this.meshes.forEach((mesh) => {
      if (mesh.material) {
        if (Array.isArray(mesh.material)) {
          mesh.material.forEach(material => material.dispose());
        } else {
          mesh.material.dispose();
        }
      }
      if (mesh.geometry) mesh.geometry.dispose();
    });
    this.bufferGeometryCache.clear();

    if (this.controls) this.controls.dispose();
    if (this.renderer) this.renderer.dispose();

    if (this.frameId) {
      cancelAnimationFrame(this.frameId);
      this.frameId = null;
    }
  }

  loadModel(xmlContent, vfs) {
    // [scene glue] release the previous model when switching scenes
    if (this.mjData) { this.clearScene(); this.mjData.delete(); this.mjData = null; }
    if (this.mjModel) { this.mjModel.delete(); this.mjModel = null; }

    this.mjModel = vfs
        ? mujoco.MjModel.from_xml_string(xmlContent, vfs)
        : mujoco.MjModel.from_xml_string(xmlContent);
    if (!this.mjModel) throw new Error('Failed to load model');
    this.mjData = new mujoco.MjData(this.mjModel);
    if (!this.mjData) throw new Error('Failed to load data');

    // [scene glue] scenes with a keyframe start from it (e.g. G1 stand)
    if (this.mjModel.nkey > 0) {
      mujoco.mj_resetDataKeyframe(this.mjModel, this.mjData, 0);
    }
    mujoco.mj_forward(this.mjModel, this.mjData);

    this.paused = true;
    const button = document.getElementById('pause-button');
    if (button) button.textContent = 'Run physics';

    this.initScene();
  }

  pauseButton() {
    this.paused = !this.paused;
    const button = document.getElementById('pause-button');
    if (button) button.textContent = this.paused ? 'Run physics' : 'Pause';
  }

  resetButton() {
    if (this.mjModel && this.mjData) {
      if (this.mjModel.nkey > 0) {
        mujoco.mj_resetDataKeyframe(this.mjModel, this.mjData, 0);
      } else {
        mujoco.mj_resetData(this.mjModel, this.mjData);
      }
      mujoco.mj_forward(this.mjModel, this.mjData);

      this.clearScene();
      this.initScene();
    }
  }

  contactButton() {
    const index = mujoco.mjtVisFlag.mjVIS_CONTACTPOINT.value;
    const value = this.mjvOption.flags[index];
    this.mjvOption.flags[index] = !value;

    const button = document.getElementById('contact-button');
    if (button) {
      button.textContent =
          this.mjvOption.flags[index] ? 'Hide Contacts' : 'Show Contacts';
    }

    this.clearScene();
    this.initScene();
  }

  // [scene glue] MuJoCo's own equivalent-inertia-box rendering (mjVIS_INERTIA)
  // — the standard way to visualize bodies whose visual meshes are not shipped
  inertiaButton(force) {
    const index = mujoco.mjtVisFlag.mjVIS_INERTIA.value;
    const value = (force !== undefined) ? !force : this.mjvOption.flags[index];
    this.mjvOption.flags[index] = !value;

    const button = document.getElementById('inertia-button');
    if (button) {
      button.textContent =
          this.mjvOption.flags[index] ? 'Hide Inertia' : 'Show Inertia';
    }

    this.clearScene();
    this.initScene();
  }

  initScene() {
    this.mjvScene = new mujoco.MjvScene(this.mjModel, this.maxGeoms);

    const pointLight = new THREE.PointLight(0xffffff, .9);
    pointLight.position.set(1.0, -1.0, 2.2);
    pointLight.castShadow = true;
    pointLight.shadow.mapSize.set(2048, 2048);
    this.scene.add(pointLight);

    const ambientLight = new THREE.AmbientLight(0xffffff, .55);
    this.scene.add(ambientLight);

    const spotLight = new THREE.SpotLight(0xffffff, .5);
    spotLight.position.set(0, 0, 2);
    spotLight.target.position.set(0, 0, 0);
    spotLight.castShadow = true;
    spotLight.shadow.mapSize.set(2048, 2048);
    this.scene.add(spotLight);
    this.scene.add(spotLight.target);
  }

  clearScene() {
    this.meshes.forEach((mesh) => {
      if (mesh.material) {
        if (Array.isArray(mesh.material)) {
          mesh.material.forEach(material => material.dispose());
        } else {
          mesh.material.dispose();
        }
      }
      if (mesh.geometry) mesh.geometry.dispose();
    });

    this.bufferGeometryCache.clear();
    this.meshes.length = 0;
    if (this.meshMap) this.meshMap.clear();
    while (this.scene.children.length > 0) {
      this.scene.remove(this.scene.children[0]);
    }
    this.mjvScene.delete();
  }

  getBufferGeometry(mjvGeom, meshId) {
    if (!(mjvGeom instanceof mujoco.MjvGeom)) {
      throw new Error('mjvGeom is not an instance of mujoco.MjvGeom');
    }

    const key = JSON.stringify([mjvGeom.type, mjvGeom.size, meshId]);
    const found = this.bufferGeometryCache.get(key);
    if (found) return [false, found];

    let geom;
    if (mjvGeom.type === mujoco.mjtGeom.mjGEOM_PLANE.value) {
      geom = new THREE.PlaneGeometry(
          2 * (mjvGeom.size[0] ? mjvGeom.size[0] : 10000),
          2 * (mjvGeom.size[1] ? mjvGeom.size[1] : 10000));
      const uv = geom.getAttribute('uv');
      for (let i = 0; i < uv.count; ++i) {
        uv.setY(i, 1 - uv.getY(i));
      }
    } else if (mjvGeom.type === mujoco.mjtGeom.mjGEOM_SPHERE.value) {
      geom = new THREE.SphereGeometry(mjvGeom.size[0]);
    } else if (mjvGeom.type === mujoco.mjtGeom.mjGEOM_CAPSULE.value) {
      geom = new CapsuleGeometry(mjvGeom.size[0], 2 * mjvGeom.size[2], 32, 16);
      geom.rotateX(0.5 * Math.PI);
    } else if (mjvGeom.type === mujoco.mjtGeom.mjGEOM_BOX.value) {
      geom = new THREE.BoxGeometry(
          2 * mjvGeom.size[0], 2 * mjvGeom.size[1], 2 * mjvGeom.size[2]);
    } else if (mjvGeom.type === mujoco.mjtGeom.mjGEOM_CYLINDER.value) {
      geom = new THREE.CylinderGeometry(
          mjvGeom.size[0], mjvGeom.size[1], 2 * mjvGeom.size[2], 32);
      geom.rotateX(0.5 * Math.PI);
    } else if (mjvGeom.type === mujoco.mjtGeom.mjGEOM_ELLIPSOID.value) {
      geom = new THREE.SphereGeometry(1);
      geom.scale(mjvGeom.size[0], mjvGeom.size[1], mjvGeom.size[2]);
    } else if (mjvGeom.type === mujoco.mjtGeom.mjGEOM_MESH.value &&
               meshId >= 0) {
      // [scene glue] meshes from the model's OWN compiled buffers
      // (mesh_vert / mesh_face) — no external geometry involved.
      // NB: mjvGeom.dataid is the render-upload slot, NOT the mesh index;
      // the true mesh id comes from model.geom_dataid[objid].
      const mid = meshId;
      const va = this.mjModel.mesh_vertadr[mid], vn = this.mjModel.mesh_vertnum[mid];
      const fa = this.mjModel.mesh_faceadr[mid], fn = this.mjModel.mesh_facenum[mid];
      const verts = new Float32Array(this.mjModel.mesh_vert.subarray(3 * va, 3 * (va + vn)));
      const faces = new Uint32Array(this.mjModel.mesh_face.subarray(3 * fa, 3 * (fa + fn)));
      geom = new THREE.BufferGeometry();
      geom.setAttribute('position', new THREE.BufferAttribute(verts, 3));
      geom.setIndex(new THREE.BufferAttribute(faces, 1));
      geom.computeVertexNormals();
    } else {
      console.log('Unsupported geom type: ', mjvGeom.type);
      geom = new THREE.BufferGeometry();
    }

    this.bufferGeometryCache.set(key, geom);
    return [true, geom];
  }

  update() {
    if (!this.mjModel || !this.mjData) return;

    this.controls.update();

    // Simulate physics for 1/60 sec
    if (!this.paused) {
      let sim_start = this.mjData.time;
      while (this.mjData.time - sim_start < 1. / 60.) {
        mujoco.mj_step(this.mjModel, this.mjData);
      }
    }

    // Update the mujoco scene
    mujoco.mjv_updateScene(
        this.mjModel, this.mjData, this.mjvOption, this.mjvPerturb,
        this.mjvCamera, mujoco.mjtCatBit.mjCAT_ALL.value, this.mjvScene);

    // [scene glue] the upstream demo maps mjv geoms to THREE meshes by array
    // index, but mjv re-sorts transparent geoms every frame (depth order), so
    // meshes swap geometry on models with transparent materials. Map by geom
    // IDENTITY (objtype/objid/type/dataid) instead; identical logic otherwise.
    const geoms = this.mjvScene.geoms;
    if (!this.meshMap) this.meshMap = new Map();
    const counts = new Map();
    const seen = new Set();
    for (let i = 0; i < geoms.size(); i++) {
      const mjvGeom = geoms.get(i);

      const meshId =
          (mjvGeom.type === mujoco.mjtGeom.mjGEOM_MESH.value &&
           mjvGeom.objtype === mujoco.mjtObj.mjOBJ_GEOM.value &&
           mjvGeom.objid >= 0)
          ? this.mjModel.geom_dataid[mjvGeom.objid]
          : mjvGeom.dataid;
      let key = mjvGeom.objtype + ':' + mjvGeom.objid + ':' + mjvGeom.type +
                ':' + meshId;
      const n = (counts.get(key) || 0); counts.set(key, n + 1);
      key += '#' + n;

      let mesh = this.meshMap.get(key);
      if (!mesh) {
        const [added, geom] = this.getBufferGeometry(mjvGeom, meshId);

        let material = new THREE.MeshPhongMaterial();
        material.color.setRGB(
            mjvGeom.rgba[0], mjvGeom.rgba[1], mjvGeom.rgba[2]);
        material.opacity = mjvGeom.rgba[3];
        material.transparent = mjvGeom.rgba[3] !== 1;

        mesh = new THREE.Mesh(geom, material);
        mesh.castShadow = true;
        mesh.receiveShadow = true;

        this.meshMap.set(key, mesh);
        this.meshes.push(mesh);
        this.scene.add(mesh);
      }
      seen.add(key);
      mesh.visible = true;

      mesh.matrixAutoUpdate = false;
      const sz = 1;
      mesh.matrix.set(
          mjvGeom.mat[0], mjvGeom.mat[1], mjvGeom.mat[2] * sz, mjvGeom.pos[0],
          mjvGeom.mat[3], mjvGeom.mat[4], mjvGeom.mat[5] * sz, mjvGeom.pos[1],
          mjvGeom.mat[6], mjvGeom.mat[7], mjvGeom.mat[8] * sz, mjvGeom.pos[2],
          0, 0, 0, 1);
      mesh.matrixWorldNeedsUpdate = true;

      mjvGeom.delete();
    }
    for (const [k, mesh] of this.meshMap) {
      if (!seen.has(k)) mesh.visible = false;
    }

    geoms.delete();
  }

  render() {
    this.renderer.render(this.scene, this.camera);
  }

  run() {
    const animate = () => {
      try {
        this.update();
        this.render();
      } catch (error) {
        console.error('Simulation error:', error);
      }
      this.frameId = requestAnimationFrame(animate);
    };
    this.frameId = requestAnimationFrame(animate);
  }
}

function setupWindowEvents(app) {
  window.addEventListener('unload', () => { app.dispose(); });
  window.addEventListener('keydown', (event) => {
    if (event.code === 'Backspace') app.resetButton();
  });
  window.addEventListener('keydown', (event) => {
    if (event.code === 'Space') app.pauseButton();
  });
  window.addEventListener('keydown', (event) => {
    if (event.key === 'c') app.contactButton();
  });
}

// [scene glue] entry point: the host page provides the loaded mujoco module
// and a {name: xmlString} map of scenes.
export async function startSimulator(mujocoModule, scenes, initial) {
  mujoco = mujocoModule;
  const app = new App();
  setupWindowEvents(app);

  const pauseButtonElement = document.getElementById('pause-button');
  if (pauseButtonElement) pauseButtonElement.onclick = () => app.pauseButton();
  const resetButtonElement = document.getElementById('reset-button');
  if (resetButtonElement) resetButtonElement.onclick = () => app.resetButton();
  const contactButtonElement = document.getElementById('contact-button');
  if (contactButtonElement) contactButtonElement.onclick = () => app.contactButton();
  const inertiaButtonElement = document.getElementById('inertia-button');
  if (inertiaButtonElement) inertiaButtonElement.onclick = () => app.inertiaButton();

  const picker = document.getElementById('scene-picker');
  const load = async (name) => {
    const sc = scenes[name];
    if (sc.load && !sc.xml) {
      if (picker) picker.disabled = true;
      const got = await sc.load(mujoco);   // may fetch assets, builds MjVFS
      sc.xml = got.xml; sc.vfs = got.vfs;
      if (picker) picker.disabled = false;
    }
    app.loadModel(sc.xml, sc.vfs);
    app.inertiaButton(!!sc.inertia);
  };
  if (picker) {
    for (const name of Object.keys(scenes)) {
      const opt = document.createElement('option');
      opt.value = name; opt.textContent = name;
      picker.appendChild(opt);
    }
    picker.value = initial;
    picker.onchange = () => load(picker.value);
  }

  window.__simApp = app;   // debug/inspection handle
  await load(initial);
  app.run();
  return app;
}
