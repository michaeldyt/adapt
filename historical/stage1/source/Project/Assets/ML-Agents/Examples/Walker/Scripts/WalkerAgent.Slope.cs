using System;
using System.Collections.Generic;
using System.Globalization;
using UnityEngine;
using Unity.MLAgents;

// Rotate the floor and the reset pose together about the spawn surface point.
// This preserves joint geometry and initial foot clearance; gravity stays vertical.
public partial class WalkerAgent
{
    BoxCollider slopeGround;
    Vector3 slopeOriginalPosition;
    Quaternion slopeOriginalRotation;
    bool slopeOriginalStatic, slopeApplied;
    Vector3 routeNormal = Vector3.up;
    float appliedSlope;
    static readonly Dictionary<Collider, WalkerAgent> SlopeOwners = new Dictionary<Collider, WalkerAgent>();

    void ApplyRouteSlope(bool enabled, Vector3 forward, float? slopeOverride = null)
    {
        if (slopeGround != null)
        {
            slopeGround.transform.SetPositionAndRotation(slopeOriginalPosition, slopeOriginalRotation);
            slopeGround.gameObject.isStatic = slopeOriginalStatic;
        }
        routeNormal = Vector3.up;
        appliedSlope = 0f;
        slopeApplied = enabled;
        if (!enabled) return;
        float degrees = slopeOverride ?? m_ResetParams.GetWithDefault("slope_degrees", 0f);
        if (float.IsNaN(degrees) || float.IsInfinity(degrees) || Mathf.Abs(degrees) > 20f)
            throw new ArgumentOutOfRangeException("slope_degrees", "Use a finite slope in [-20,20] degrees.");
        if (slopeGround == null)
        {
            for (Transform t = transform; t != null; t = t.parent)
            {
                var candidate = t.Find("Ground");
                if (candidate != null) { slopeGround = candidate.GetComponent<BoxCollider>(); break; }
            }
            if (slopeGround == null || slopeGround.isTrigger || !slopeGround.CompareTag("ground"))
                throw new InvalidOperationException("Slope requires this arena's non-trigger Ground BoxCollider.");
            if (SlopeOwners.TryGetValue(slopeGround, out var owner) && owner != null && owner != this)
                throw new InvalidOperationException("Slope requires a separate Ground for each Walker.");
            SlopeOwners[slopeGround] = this;
            slopeOriginalPosition = slopeGround.transform.position;
            slopeOriginalRotation = slopeGround.transform.rotation;
            slopeOriginalStatic = slopeGround.gameObject.isStatic;
            if (Vector3.Dot(slopeGround.transform.up, Vector3.up) < 0.9999f)
                throw new InvalidOperationException("Slope control expects an initially horizontal Ground.");
        }
        var renderer = slopeGround.GetComponent<Renderer>();
        if (degrees != 0f && renderer != null && renderer.isPartOfStaticBatch)
            throw new InvalidOperationException("Moving slope is statically batched. Disable Static Batching before building this scene.");
        Physics.SyncTransforms();
        var ray = new Ray(hips.position + Vector3.up * 50f, Vector3.down);
        if (!slopeGround.Raycast(ray, out var hit, 100f))
            throw new InvalidOperationException("Slope spawn is not over its own Ground.");
        var pivot = hit.point;
        var rotation = Quaternion.AngleAxis(degrees, Vector3.Cross(forward, Vector3.up).normalized);
        // Zero must preserve the old pose exactly, for the regression control.
        if (degrees != 0f)
        {
            slopeGround.gameObject.isStatic = false;
            slopeGround.transform.SetPositionAndRotation(
                pivot + rotation * (slopeOriginalPosition - pivot), rotation * slopeOriginalRotation);
            // Capture first: setting a parent Transform must not double-transform children.
            var parts = m_JdController.bodyPartsList;
            var positions = new Vector3[parts.Count];
            var rotations = new Quaternion[parts.Count];
            for (int i = 0; i < parts.Count; i++)
            {
                positions[i] = pivot + rotation * (parts[i].rb.position - pivot);
                rotations[i] = rotation * parts[i].rb.rotation;
            }
            for (int i = 0; i < parts.Count; i++)
            {
                parts[i].rb.position = positions[i];
                parts[i].rb.rotation = rotations[i];
                parts[i].rb.linearVelocity = Vector3.zero;
                parts[i].rb.angularVelocity = Vector3.zero;
            }
        }
        Physics.SyncTransforms();
        routeNormal = slopeGround.transform.up.normalized;
        var tangent = Vector3.ProjectOnPlane(forward, routeNormal).normalized;
        appliedSlope = Mathf.Atan2(tangent.y, Vector3.ProjectOnPlane(tangent, Vector3.up).magnitude) * Mathf.Rad2Deg;
        if (Mathf.Abs(appliedSlope - degrees) > 0.01f)
            throw new InvalidOperationException("Applied ground slope does not match requested slope.");
        Academy.Instance.StatsRecorder.Add("Applied/SlopeDegrees", appliedSlope);
    }

    Vector3 RouteDesiredVelocity(Vector3 heading)
    {
        if (routeEnabled && slopeApplied && appliedSlope != 0f)
            heading = Vector3.ProjectOnPlane(heading, routeNormal).normalized;
        return heading * MTargetWalkingSpeed;
    }

    void ValidateSlopeGoal()
    {
        if (!slopeApplied) return;
        var ray = new Ray(routeGoal + Vector3.up * 50f, Vector3.down);
        if (!slopeGround.Raycast(ray, out var hit, 100f))
            throw new InvalidOperationException("Slope goal is outside its Ground; shorten route_distance.");
    }

    string SlopeCsvValues => string.Format(CultureInfo.InvariantCulture,
        "{0},{1:F4},{2:F5},{3:F5},{4:F5}", slopeApplied ? 1 : 0,
        appliedSlope, routeNormal.x, routeNormal.y, routeNormal.z);
}
