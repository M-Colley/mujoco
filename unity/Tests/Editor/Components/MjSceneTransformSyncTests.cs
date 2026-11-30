// Copyright 2026 DeepMind Technologies Limited
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

using System;
using NUnit.Framework;
using UnityEngine;

namespace Mujoco {

[TestFixture]
public class MjSceneTransformSyncTests {
  private MjScene _scene;
  private MjBody _body;
  private MjInertial _inertia;
  private MjHingeJoint _joint;
  private MjActuator _actuator;
  private MjMocapBody _mocap;

  [SetUp]
  public void SetUp() {
    _scene = MjScene.Instance;
    _body = new GameObject("body").AddComponent<MjBody>();
    _inertia = new GameObject("inertia").AddComponent<MjInertial>();
    _inertia.transform.parent = _body.transform;
    _joint = new GameObject("joint").AddComponent<MjHingeJoint>();
    _joint.transform.parent = _body.transform;
    _joint.Velocity = 10;
    _actuator = new GameObject("actuator").AddComponent<MjActuator>();
    _actuator.Joint = _joint;
    _mocap = new GameObject("mocap").AddComponent<MjMocapBody>();
  }

  [TearDown]
  public void TearDown() {
    UnityEngine.Object.DestroyImmediate(_mocap.gameObject);
    UnityEngine.Object.DestroyImmediate(_actuator.gameObject);
    UnityEngine.Object.DestroyImmediate(_joint.gameObject);
    UnityEngine.Object.DestroyImmediate(_inertia.gameObject);
    UnityEngine.Object.DestroyImmediate(_body.gameObject);
    UnityEngine.Object.DestroyImmediate(_scene.gameObject);
  }

  private unsafe Quaternion MjBodyRotation() {
    return MjEngineTool.UnityQuaternion(
        MjEngineTool.MjQuaternionAtEntry(_scene.Data->xquat, _body.MujocoId));
  }

  [Test]
  public void TransformsSyncAfterEveryStepByDefault() {
    _scene.CreateScene();
    // xquat lags qpos by one step, so the second step moves the body.
    _scene.StepScene();
    _scene.StepScene();
    Assert.That(Quaternion.Angle(MjBodyRotation(), Quaternion.identity), Is.GreaterThan(0.1f));
    Assert.That(Quaternion.Angle(_body.transform.rotation, MjBodyRotation()), Is.LessThan(1e-3f));
  }

  [Test]
  public void DeferredTransformSyncKeepsTransformsUntilSync() {
    _scene.SyncTransformsEveryStep = false;
    _scene.CreateScene();
    _scene.StepScene();
    _scene.StepScene();
    Assert.That(Quaternion.Angle(MjBodyRotation(), Quaternion.identity), Is.GreaterThan(0.1f));
    Assert.That(Quaternion.Angle(_body.transform.rotation, Quaternion.identity), Is.LessThan(1e-3f));
    _scene.SyncUnityToMjState();
    Assert.That(Quaternion.Angle(_body.transform.rotation, MjBodyRotation()), Is.LessThan(1e-3f));
  }

  [Test]
  public unsafe void DeferredTransformSyncStillSyncsOtherComponentsEveryStep() {
    _scene.SyncTransformsEveryStep = false;
    _scene.CreateScene();
    _actuator.Control = 0.5f;
    _mocap.transform.position = new Vector3(1, 2, 3);
    _scene.StepScene();
    Assert.That(_scene.Data->ctrl[_actuator.MujocoId], Is.EqualTo(0.5).Within(1e-6));
    var mocapPosition = MjEngineTool.UnityVector3(
        MjEngineTool.MjVector3AtEntry(_scene.Data->mocap_pos, _mocap.MujocoId));
    Assert.That((mocapPosition - new Vector3(1, 2, 3)).magnitude, Is.LessThan(1e-5f));
    Assert.That(_joint.Configuration, Is.GreaterThan(0));
  }
}
}
