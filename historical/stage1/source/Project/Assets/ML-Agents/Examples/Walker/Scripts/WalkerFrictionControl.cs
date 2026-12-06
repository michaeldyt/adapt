using System;
using System.Collections.Generic;
using System.Globalization;
using UnityEngine;
using Unity.MLAgents;

// One runtime instance per Walker. Shared prefab/material assets are never mutated.
public sealed class WalkerFrictionControl : MonoBehaviour
{
    readonly Dictionary<Collider, PhysicsMaterial> originals = new Dictionary<Collider, PhysicsMaterial>();
    readonly List<PhysicsMaterial> owned = new List<PhysicsMaterial>();
    static readonly Dictionary<Collider, WalkerFrictionControl> owners = new Dictionary<Collider, WalkerFrictionControl>();
    Collider ground;
    PhysicsMaterial groundMaterial;
    bool active;
    const float BodyFriction = 0.6f;

    public float StaticFriction => active ? ground.sharedMaterial.staticFriction : -1f;
    public float DynamicFriction => active ? ground.sharedMaterial.dynamicFriction : -1f;

    public string CsvValues => active
        ? string.Format(CultureInfo.InvariantCulture, "1,{0:F4},{1:F4},{2:F4},{3}",
            ground.sharedMaterial.staticFriction, ground.sharedMaterial.dynamicFriction, BodyFriction, ground.sharedMaterial.frictionCombine)
        : "0,-1,-1,-1,Original"; // -1 means original/default material, not zero friction.

    public void Apply(bool enabled, float coefficient, bool useMinimum)
    {
        if (!enabled) { Restore(); return; }
        if (float.IsNaN(coefficient) || float.IsInfinity(coefficient) || coefficient < 0f || coefficient > 1f)
            throw new ArgumentOutOfRangeException(nameof(coefficient), "ground_friction must be in [0,1].");
        if (!active)
        {
            // Find the nearest ancestor with a direct Ground child, not a neighbouring arena.
            for (Transform t = transform; t != null; t = t.parent)
            {
                Transform candidate = t.Find("Ground");
                if (candidate != null) { ground = candidate.GetComponent<Collider>(); break; }
            }
            if (ground == null || ground.isTrigger || !ground.CompareTag("ground"))
                throw new InvalidOperationException("Fixed-route friction: cannot find the arena's non-trigger Ground collider.");
            if (owners.TryGetValue(ground, out var other) && other != null && other != this)
                throw new InvalidOperationException("Two Walkers share one Ground: independent friction is not supported.");
            owners[ground] = this;
            groundMaterial = Assign(ground, "WalkerGroundFriction");
            var joints = GetComponent<Unity.MLAgentsExamples.JointDriveController>();
            foreach (var part in joints.bodyPartsList)
            {
                foreach (var collider in part.rb.GetComponentsInChildren<Collider>())
                {
                    if (collider.isTrigger || collider.attachedRigidbody != part.rb || originals.ContainsKey(collider)) continue;
                    var mat = Assign(collider, "WalkerBodyFriction");
                    mat.staticFriction = mat.dynamicFriction = BodyFriction;
                }
            }
            active = true;
        }
        var combine = useMinimum ? PhysicsMaterialCombine.Minimum : PhysicsMaterialCombine.Average;
        foreach (var mat in owned) mat.frictionCombine = combine;
        groundMaterial.staticFriction = groundMaterial.dynamicFriction = coefficient;
        var stats = Academy.Instance.StatsRecorder;
        stats.Add("Applied/GroundStaticFriction", ground.sharedMaterial.staticFriction);
        stats.Add("Applied/GroundDynamicFriction", ground.sharedMaterial.dynamicFriction);
        stats.Add("Applied/BodyFriction", BodyFriction);
    }

    PhysicsMaterial Assign(Collider collider, string label)
    {
        var original = collider.sharedMaterial;
        originals.Add(collider, original);
        var mat = original != null ? Instantiate(original) : new PhysicsMaterial(label);
        mat.name = label + "-" + GetInstanceID();
        mat.hideFlags = HideFlags.DontSave;
        mat.frictionCombine = PhysicsMaterialCombine.Average;
        // Retain original restitution/bounce settings when a material is present.
        owned.Add(mat);
        collider.sharedMaterial = mat;
        return mat;
    }

    void Restore()
    {
        foreach (var pair in originals) if (pair.Key != null) pair.Key.sharedMaterial = pair.Value;
        originals.Clear();
        foreach (var material in owned) if (material != null) Destroy(material);
        owned.Clear();
        if (ground != null && owners.TryGetValue(ground, out var owner) && owner == this) owners.Remove(ground);
        groundMaterial = null;
        active = false;
    }
    void OnDestroy() { Restore(); }
}
