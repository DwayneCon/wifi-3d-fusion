// WiFi-3D-Fusion JavaScript Visualization
// Real-time 3D visualization with Three.js

let scene, camera, renderer, controls;
let skeletons = [];
let groundPlane;
let animationFrameId;

// Initialize Three.js scene
function initThreeJS() {
    const container = document.getElementById('three-container');
    
    // Scene setup
    scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0a0a0a);
    
    // Camera setup
    camera = new THREE.PerspectiveCamera(75, container.clientWidth / container.clientHeight, 0.1, 1000);
    camera.position.set(5, 5, 5);
    camera.lookAt(0, 0, 0);
    
    // Renderer setup
    renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    container.appendChild(renderer.domElement);
    
    // Controls
    if (typeof THREE.OrbitControls !== 'undefined') {
        controls = new THREE.OrbitControls(camera, renderer.domElement);
        controls.enableDamping = true;
        controls.dampingFactor = 0.05;
    }
    
    // Lighting
    const ambientLight = new THREE.AmbientLight(0x404040, 0.4);
    scene.add(ambientLight);
    
    const directionalLight = new THREE.DirectionalLight(0xffffff, 0.8);
    directionalLight.position.set(10, 10, 5);
    directionalLight.castShadow = true;
    scene.add(directionalLight);
    
    // Ground plane
    const groundGeometry = new THREE.PlaneGeometry(10, 10);
    const groundMaterial = new THREE.MeshLambertMaterial({ color: 0x222222, transparent: true, opacity: 0.3 });
    groundPlane = new THREE.Mesh(groundGeometry, groundMaterial);
    groundPlane.rotation.x = -Math.PI / 2;
    groundPlane.receiveShadow = true;
    scene.add(groundPlane);
    
    // Grid helper
    const gridHelper = new THREE.GridHelper(10, 10, 0x444444, 0x444444);
    scene.add(gridHelper);
    
    // Axes helper
    const axesHelper = new THREE.AxesHelper(2);
    scene.add(axesHelper);
    
    // Handle window resize
    window.addEventListener('resize', onWindowResize, false);
    
    // Start animation loop
    animate();
}

// Handle window resize
function onWindowResize() {
    const container = document.getElementById('three-container');
    camera.aspect = container.clientWidth / container.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(container.clientWidth, container.clientHeight);
}

// Create skeleton from joint positions
function createSkeleton(joints, personId) {
    const skeletonGroup = new THREE.Group();
    skeletonGroup.name = `skeleton_${personId}`;
    
    // Joint spheres
    const jointGeometry = new THREE.SphereGeometry(0.05, 8, 6);
    const jointMaterial = new THREE.MeshLambertMaterial({ color: 0x00ff88 });
    
    joints.forEach((joint, index) => {
        const sphere = new THREE.Mesh(jointGeometry, jointMaterial);
        sphere.position.set(joint[0], joint[2], joint[1]); // Swap Y and Z for proper orientation
        sphere.castShadow = true;
        skeletonGroup.add(sphere);
    });
    
    // Skeleton connections (simplified body structure)
    const connections = [
        [0, 1], [1, 2], [2, 3], [3, 4],  // Head to torso
        [1, 5], [5, 6], [6, 7],          // Left arm
        [1, 8], [8, 9], [9, 10],         // Right arm
        [2, 11], [11, 12], [12, 13],     // Left leg
        [2, 14], [14, 15], [15, 16]      // Right leg
    ];
    
    const lineGeometry = new THREE.BufferGeometry();
    const lineMaterial = new THREE.LineBasicMaterial({ color: 0x00ff88, linewidth: 2 });
    
    connections.forEach(([start, end]) => {
        if (start < joints.length && end < joints.length) {
            const points = [
                new THREE.Vector3(joints[start][0], joints[start][2], joints[start][1]),
                new THREE.Vector3(joints[end][0], joints[end][2], joints[end][1])
            ];
            const lineGeometry = new THREE.BufferGeometry().setFromPoints(points);
            const line = new THREE.Line(lineGeometry, lineMaterial);
            skeletonGroup.add(line);
        }
    });
    
    return skeletonGroup;
}

// Update visualization with new data
function updateVisualization(data) {
    if (!data || !data.persons) return;
    
    // Clear existing skeletons
    skeletons.forEach(skeleton => {
        scene.remove(skeleton);
    });
    skeletons = [];
    
    // Add new skeletons
    data.persons.forEach(person => {
        if (person.skeleton && person.skeleton.length > 0) {
            const skeleton = createSkeleton(person.skeleton, person.id);
            scene.add(skeleton);
            skeletons.push(skeleton);
        }
    });
    
    // Update UI elements
    updateUI(data);
}

// Update UI elements
function updateUI(data) {
    // Status panel
    document.getElementById('fps').textContent = Math.round(data.fps || 0);
    document.getElementById('person-count').textContent = data.persons ? data.persons.length : 0;
    document.getElementById('signal-strength').textContent = data.signal_strength ? Math.round(data.signal_strength) + ' dBm' : '-';
    
    // System metrics
    if (data.system_metrics) {
        document.getElementById('cpu-usage').textContent = Math.round(data.system_metrics.cpu_usage || 0) + '%';
        document.getElementById('memory-usage').textContent = (data.system_metrics.memory_usage || 0).toFixed(1) + '%';
        document.getElementById('uptime').textContent = Math.round(data.system_metrics.uptime || 0) + 's';
    }
    
    // CSI analytics
    if (data.metrics && data.metrics.environment) {
        document.getElementById('signal-variance').textContent = (data.metrics.environment.signal_variance || 0).toFixed(3);
        document.getElementById('activity-level').textContent = (data.metrics.environment.activity || 0).toFixed(2);
        document.getElementById('frame-time').textContent = Math.round(data.metrics.environment.frame_time || 0) + 'ms';
    }
    
    // Detection analytics
    if (data.detection_analytics) {
        document.getElementById('avg-confidence').textContent = Math.round(data.detection_analytics.average_confidence || 0) + '%';
        document.getElementById('tracking-stability').textContent = Math.round((data.detection_analytics.tracking_stability || 0) * 100) + '%';
        document.getElementById('detection-range').textContent = (data.detection_analytics.detection_range_m || 0).toFixed(1) + 'm';
    }
    
    // Activity log with incremental updates to prevent any blinking
    if (data.activity && data.activity.length > 0) {
        const activityLog = document.getElementById('activity-log');
        
        // Initialize cache if not exists
        if (!window.activityLogCache) {
            window.activityLogCache = [];
            window.activityLogElements = new Map(); // Map activity IDs to DOM elements
        }
        
        // Find new activities that aren't in cache
        const newActivities = data.activity.filter(activity => {
            const activityId = `${activity.timestamp}-${activity.message}`;
            return !window.activityLogCache.some(cached => 
                `${cached.timestamp}-${cached.message}` === activityId
            );
        });
        
        // Add only new activities incrementally
        newActivities.forEach(activity => {
            const activityId = `${activity.timestamp}-${activity.message}`;
            
            // Create new activity element
            const activityItem = document.createElement('div');
            activityItem.className = 'activity-item';
            activityItem.innerHTML = `
                <span class="timestamp">${activity.timestamp}</span>
                <span class="message">${activity.message}</span>
            `;
            
            // Add to DOM with smooth appearance
            activityItem.style.opacity = '0';
            activityItem.style.transform = 'translateY(-10px)';
            activityLog.appendChild(activityItem);
            
            // Store reference
            window.activityLogElements.set(activityId, activityItem);
            
            // Animate in
            requestAnimationFrame(() => {
                activityItem.style.transition = 'opacity 0.3s ease, transform 0.3s ease';
                activityItem.style.opacity = '1';
                activityItem.style.transform = 'translateY(0)';
            });
        });
        
        // Remove old activities that are no longer in the data (keep last 8)
        const currentActivityIds = new Set(data.activity.slice(-8).map(activity => 
            `${activity.timestamp}-${activity.message}`
        ));
        
        // Remove elements that are no longer in current data
        window.activityLogElements.forEach((element, activityId) => {
            if (!currentActivityIds.has(activityId)) {
                // Animate out then remove
                element.style.transition = 'opacity 0.2s ease, transform 0.2s ease';
                element.style.opacity = '0';
                element.style.transform = 'translateY(-10px)';
                setTimeout(() => {
                    if (element.parentNode) {
                        element.parentNode.removeChild(element);
                    }
                    window.activityLogElements.delete(activityId);
                }, 200);
            }
        });
        
        // Update cache to match current data
        window.activityLogCache = [...data.activity.slice(-8)];
        
        // Auto-scroll to bottom only if new activities were added
        if (newActivities.length > 0) {
            setTimeout(() => {
                activityLog.scrollTop = activityLog.scrollHeight;
            }, 100);
        }
    }
}

// Animation loop
function animate() {
    animationFrameId = requestAnimationFrame(animate);
    
    if (controls) {
        controls.update();
    }
    
    // Animate ground effects
    if (groundPlane) {
        groundPlane.material.opacity = 0.3 + 0.1 * Math.sin(Date.now() * 0.001);
    }
    
    // Auto-rotate if enabled
    const autoRotateCheckbox = document.getElementById('auto-rotate');
    if (autoRotateCheckbox && autoRotateCheckbox.checked && controls) {
        controls.autoRotate = true;
        controls.autoRotateSpeed = 1.0;
    } else if (controls) {
        controls.autoRotate = false;
    }
    
    renderer.render(scene, camera);
}

// Fetch data from server
async function fetchData() {
    try {
        const response = await fetch('/data');
        if (response.ok) {
            const data = await response.json();
            updateVisualization(data);
        }
    } catch (error) {
        console.warn('Failed to fetch data:', error);
    }
}

// Initialize visualization controls
function initControls() {
    const showSkeletonsCheckbox = document.getElementById('show-skeletons');
    const showGroundCheckbox = document.getElementById('show-ground');
    
    if (showSkeletonsCheckbox) {
        showSkeletonsCheckbox.addEventListener('change', (e) => {
            skeletons.forEach(skeleton => {
                skeleton.visible = e.target.checked;
            });
        });
    }
    
    if (showGroundCheckbox) {
        showGroundCheckbox.addEventListener('change', (e) => {
            if (groundPlane) {
                groundPlane.visible = e.target.checked;
            }
        });
    }
}

// Initialize everything when the page loads
document.addEventListener('DOMContentLoaded', () => {
    console.log('WiFi-3D-Fusion Visualization Starting...');
    
    initThreeJS();
    initControls();
    
    // Start data fetching
    fetchData();
    setInterval(fetchData, 100); // 10 FPS
    
    console.log('Visualization initialized successfully');
});

// Cleanup on page unload
window.addEventListener('beforeunload', () => {
    if (animationFrameId) {
        cancelAnimationFrame(animationFrameId);
    }
});